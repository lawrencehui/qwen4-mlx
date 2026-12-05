"""The experts at prefill on real weights, real inputs and real routing: what each step of mlx's path costs, and
mlx's sorted gather matmul compiled with other tile sizes.

python probes/expert_lab.py MODEL_DIR [--ctx 2048] [--layers 3 20 36] [--reps 7]

Runs one prompt forward, keeps the input and the routing of the experts of a few layers, then on each:
  1. times every step of the stock path alone (inputs already evaluated): sort, row gather, the gate|up matmul,
     SwiGLU, the down matmul, unsort;
  2. times mlx's affine_gather_qmm_rhs (built from the installed headers as a custom kernel) with other tile sizes
     BM x BN, BK input columns per step, WM x WN simdgroups, alternately with the stock op, and checks each bitwise.
mlx's dispatch uses BM 16, BN 32, BK 32, WM 1, WN 2 on every GPU before the M5 ("TODO: Tune the block sizes").
"""
import argparse, pathlib, re, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "probes"))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402
import qwen4_prefill as PF  # noqa: E402
from qwen4_prefill import _txt  # noqa: E402
from probes.lab_kernels import mlx_header  # noqa: E402

MOE = K.MOE
_rhs_hdr = {}
_k = {}
HACKS = {  # what to leave out of the tile loop, to see what each part costs (the output is then garbage)
    "no multiply": [(r"mma_op\.mma\(As, Bs\);", "")],
    "no weight unpack": [(r"loader_b\.load_unsafe\(\);", ""), (r"loader_b\.load_safe\([^;]*;", "")],
    "no input copy": [(r"loader_a\.load_unsafe\(\);", ""), (r"loader_a\.load_safe\([^;]*;", "")],
}
HACKS["no unpack, no copy"] = HACKS["no weight unpack"] + HACKS["no input copy"]


def rhs_header(hack=None):
    """mlx_header() plus mlx's affine_gather_qmm_rhs kernel body as a plain function (threadgroup buffers passed in)."""
    if hack not in _rhs_hdr:
        q = _txt("quantized.h")
        at = q.index("[[kernel]] void affine_gather_qmm_rhs(")
        a, b = q.rindex("template <", 0, at), q.index("template <", at)
        body = q[a:b].replace("[[kernel]] void affine_gather_qmm_rhs(",
                              "METAL_FUNC void lab_gather_qmm_rhs(\n    threadgroup T* Xs,\n    threadgroup T* Ws,")
        body = re.sub(r"\s*\[\[buffer\(\d+\)\]\]", "", body)
        body = re.sub(r"const constant int& (\w+)", r"const int \1", body)
        body, c1 = re.subn(r"\n\s*threadgroup T Xs\[[^;]*;", "", body)
        body, c2 = re.subn(r"\n\s*threadgroup T Ws\[[^;]*;", "", body)
        assert c1 == 1 and c2 == 1, (c1, c2)
        h = mlx_header() + "\n" + body
        for pat, rep in HACKS.get(hack, []):
            h, c = re.subn(pat, rep, h)
            assert c, pat
        _rhs_hdr[hack] = h
    return _rhs_hdr[hack]


def rhs(x, w, sc, bi, off, gs, bits, BM, BN, BK, WM, WN, hack=None):
    """x [R, K] bf16, rows sorted by expert; w [E, N, K packed]; off [E] int32 first row of each expert -> [R, N]."""
    R, Kd = x.shape
    E, N = w.shape[0], w.shape[1]
    key = (E, N, Kd, gs, bits, BM, BN, BK, WM, WN, hack)
    if key not in _k:
        src = f"""
  threadgroup bfloat16_t Xs[{BM} * ({BK} + 8)];
  threadgroup bfloat16_t Ws[{BN} * ({BK} + 8)];
  lab_gather_qmm_rhs<bfloat16_t, {gs}, {bits}, false, true, {BM}, {BN}, {BK}, {WM}, {WN}>(
      Xs, Ws, x, (const device uint32_t*)w, sc, bi, (const device int32_t*)off, out, x_shape[0], {N}, {Kd}, {E},
      threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""
        tag = "".join(ch for ch in (hack or "full") if ch.isalnum())
        _k[key] = mx.fast.metal_kernel(name=f"lab_rhs_{E}_{N}_{Kd}_{gs}_{bits}_{BM}_{BN}_{BK}_{WM}_{WN}_{tag}",
                                       input_names=["x", "w", "sc", "bi", "off"], output_names=["out"], source=src,
                                       header=rhs_header(hack))
    ny = min(R, -(-R // BM) + E - 1)
    (out,) = _k[key](inputs=[x, w, sc, bi, off], grid=(32 * -(-N // BN), WN * ny, WM), threadgroup=(32, WN, WM),
                     output_shapes=[(R, N)], output_dtypes=[x.dtype])
    return out


_GMMA_SRC = r"""
  // mlx's affine_qmv_mma (quantized.h), one simdgroup per tile of 8 * TM sorted rows of one expert: the packed
  // weights and the inputs go from device memory straight into the 8 x 8 block multiply.
  using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;
  using frag_t = Frag::frag_type;
  const uint simd_lid = thread_index_in_simdgroup;
  int row, group;
  short rows;
  if (!schedule_row_tile<8 * TM>((const device int32_t*)off, E, x_shape[0], threadgroup_position_in_grid.y, simd_lid,
                                 row, group, rows)) {
    return;
  }
  const short2 coord = Frag::get_coord(simd_lid);
  const short fn = coord.x;
  const short fm = coord.y;
  const int row_bytes = K / 2;
  const int row_scales = K / GS;
  const int y_col = threadgroup_position_in_grid.x * BN;
  const int64_t wrow = int64_t(group) * N + y_col + fm;
  auto wl = (const device uint8_t*)w + wrow * row_bytes + 8 * fn;
  const device bfloat16_t* scp = sc + wrow * row_scales + 16 * fn / GS;
  const device bfloat16_t* bip = bi + wrow * row_scales + 16 * fn / GS;
  const device bfloat16_t* xp = x + int64_t(row + fn) * K + 16 * fm;

  bool x_rows[TM][2];
  frag_t C[TN][TM];
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) x_rows[mt][j] = 8 * mt + fn + j < rows;
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) C[t][mt] = frag_t(0);
  }
  for (int k = 0; k < K; k += 128) {
    vec<bfloat16_t, 8> xs[TM][2][2];
    STEEL_PRAGMA_UNROLL
    for (short mt = 0; mt < TM; mt++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 2; j++) {
        const device bfloat16_t* xr = xp + (8 * mt + j) * int64_t(K) + k;
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          xs[mt][j][h] = x_rows[mt][j] ? *(const device vec<bfloat16_t, 8>*)(xr + 8 * h) : vec<bfloat16_t, 8>(0);
        }
      }
    }
    uint ws[TN][4];
    float scl[TN];
    float bsl[TN];
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      const uint4 v = *(const device uint4*)(wl + 8 * t * int64_t(row_bytes) + k / 2);
      ws[t][0] = v.x; ws[t][1] = v.y; ws[t][2] = v.z; ws[t][3] = v.w;
      const int64_t si = 8 * t * int64_t(row_scales) + k / GS;
      scl[t] = float(scp[si]);
      bsl[t] = float(bip[si]);
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < 4; g++) {
      frag_t b[4][TM];
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; i++) {
        const short f = 4 * g + i;
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TM; mt++) {
          b[i][mt] = frag_t(float(xs[mt][0][f / 8][f % 8]), float(xs[mt][1][f / 8][f % 8]));
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t++) {
        const uint lo = ws[t][g / 2];
        const uint hi = ws[t][2 + g / 2];
        const uint q = (g % 2) == 0 ? (lo & 0xffff) | (hi << 16) : (lo >> 16) | (hi & 0xffff0000);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; i++) {
          const uint pq = (q >> (4 * i)) & 0x000f000f;
          const half2 v = as_type<half2>(pq | 0x64006400) - half2(1024.0h);
          frag_t a(fma(float(v.x), scl[t], bsl[t]), fma(float(v.y), scl[t], bsl[t]));
          STEEL_PRAGMA_UNROLL
          for (short mt = 0; mt < TM; mt++) Frag::mma(C[t][mt], a, b[i][mt], C[t][mt]);
        }
      }
    }
  }
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) {
      if (x_rows[mt][j]) {
        device bfloat16_t* yr = out + int64_t(row + 8 * mt + fn + j) * N + y_col + fm;
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; t++) yr[8 * t] = static_cast<bfloat16_t>(C[t][mt][j]);
      }
    }
  }
"""


def gmma(x, w, sc, bi, off, gs, TM, BN):
    """As rhs(), by direct loads: one simdgroup computes 8 * TM rows x BN columns of one expert (4-bit only)."""
    R, Kd = x.shape
    E, N = w.shape[0], w.shape[1]
    key = ("gmma", E, N, Kd, gs, TM, BN)
    if key not in _k:
        hdr = mlx_header() + (f"\nconstant constexpr int TM = {TM};\nconstant constexpr int BN = {BN};\n"
                              f"constant constexpr int TN = {BN // 8};\nconstant constexpr int K = {Kd};\n"
                              f"constant constexpr int N = {N};\nconstant constexpr int E = {E};\n"
                              f"constant constexpr int GS = {gs};\n")
        _k[key] = mx.fast.metal_kernel(name=f"lab_gmma_{E}_{N}_{Kd}_{gs}_{TM}_{BN}", input_names=["x", "w", "sc", "bi", "off"],
                                       output_names=["out"], source=_GMMA_SRC, header=hdr)
    BM = 8 * TM
    ny = min(R, -(-R // BM) + E - 1)
    (out,) = _k[key](inputs=[x, w, sc, bi, off], grid=(32 * (N // BN), ny, 1), threadgroup=(32, 1, 1),
                     output_shapes=[(R, N)], output_dtypes=[x.dtype])
    return out


def med(fn, reps):
    mx.eval(fn())
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


def bits_equal(a, b):
    mx.eval(a, b)
    return bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--layers", type=int, nargs="*", default=[3, 20, 36])
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--parts", action="store_true", help="only the split of the matmul time into its parts")
    ap.add_argument("--stage-y", action="store_true", help="only: stage Y (qwen4_prefill.y_call) against the stock "
                    "SwitchGLU call and a float32 reference, and its two kernels timed alone")
    ap.add_argument("--direct", action="store_true", help="only: the direct-load block multiply (mlx's qmv_mma per "
                    "expert tile) against the stock op and the best tile size")
    ap.add_argument("--split", action="store_true", help="only: big tiles for the full 64-row tiles of each expert, "
                    "small tiles for what is left, as two calls on the two row sets")
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True)
    K.FLAGS["V"] = False
    mx.set_cache_limit(2 << 30)
    seen = []
    inner = MOE.SwitchGLU.__call__

    def cap(self, x, indices):
        seen.append((self, x, indices))
        return inner(self, x, indices)

    MOE.SwitchGLU.__call__ = cap
    ids = tok.encode("[run 1] " + (HERE / "prompt_text.txt").read_text())
    while len(ids) < a.ctx:
        ids = ids + ids
    cache = model.make_cache()
    model(mx.array(ids[:a.ctx])[None], cache=cache)
    MOE.SwitchGLU.__call__ = inner
    picks = [seen[i] for i in a.layers]
    mx.eval([p[1] for p in picks], [p[2] for p in picks])
    del cache, seen
    mx.clear_cache()
    variants = [(16, 32, 32, 1, 2), (32, 32, 32, 1, 2), (32, 32, 32, 2, 2), (16, 64, 32, 1, 2), (32, 64, 32, 1, 2),
                (32, 64, 32, 2, 2), (64, 32, 32, 2, 2), (64, 64, 32, 2, 2), (32, 32, 64, 2, 2), (64, 64, 64, 2, 2)]
    for li, (sw, x, indices) in zip(a.layers, picks):
        f, d = sw._fused_gu, sw.down_proj
        S, Kx = indices.shape[1], indices.shape[2]
        E = f["w"].shape[0]
        flat = indices.reshape(-1)
        order = mx.argsort(flat)
        inv = mx.argsort(order)
        sidx = flat[order]
        x2 = x.reshape(S, -1)
        xs = x2[order // Kx]
        off = mx.searchsorted(sidx.astype(mx.int32), mx.arange(E).astype(mx.int32)).astype(mx.int32)
        cnt = mx.concatenate([off[1:], mx.array([S * Kx], dtype=mx.int32)]) - off
        gq = lambda xx, w, s, b, gs: mx.gather_qmm(xx[:, None, :], w, s, b, rhs_indices=sidx, transpose=True,  # noqa: E731
                                                   group_size=gs, bits=4, mode="affine", sorted_indices=True)[:, 0, :]
        gu = gq(xs, f["w"], f["s"], f["b"], f["gs"])
        x_gate, x_up = mx.split(gu, f["offs"], axis=-1)
        act = sw.activation(x_up, x_gate)
        dn = gq(act, d.weight, d.scales, d.biases, d.group_size)
        mx.eval(order, inv, sidx, xs, off, cnt, gu, act, dn)
        c = sorted(cnt.tolist())
        print(f"\nlayer {li}: {S} tokens x {Kx} experts of {E}; rows per expert min {c[0]} / median {c[E // 2]} / "
              f"max {c[-1]}; experts with fewer than 16 rows: {sum(v < 16 for v in c)}", flush=True)
        steps = {
            "sort (2 argsorts + take)": lambda: (mx.argsort(flat), mx.argsort(order), flat[order]),
            "gather the rows of x": lambda: x2[order // Kx],
            "gate|up matmul": lambda: gq(xs, f["w"], f["s"], f["b"], f["gs"]),
            "SwiGLU": lambda: sw.activation(*reversed(mx.split(gu, f["offs"], axis=-1))),
            "down matmul": lambda: gq(act, d.weight, d.scales, d.biases, d.group_size),
            "unsort": lambda: dn[inv],
            "the whole SwitchGLU call": lambda: inner(sw, x, indices),
        }
        for n, fn in steps.items():
            print(f"  {n:28s} {med(fn, a.reps):7.2f} ms", flush=True)
        if a.stage_y:
            # float32 reference: the dequantized weights, every op in float32
            f32 = lambda v: v.astype(mx.float32)  # noqa: E731  (float32 scales: the weights are not rounded to bf16)
            wg = mx.dequantize(f["w"], f32(f["s"]), f32(f["b"]), group_size=f["gs"], bits=4)
            wd = mx.dequantize(d.weight, f32(d.scales), f32(d.biases), group_size=d.group_size, bits=4)
            assert wg.dtype == mx.float32 and wd.dtype == mx.float32
            g32 = mx.gather_mm(xs.astype(mx.float32)[:, None, :], wg.swapaxes(-1, -2), rhs_indices=sidx, sorted_indices=True)
            ga, up = mx.split(g32, f["offs"], axis=-1)
            a32 = ga * mx.sigmoid(ga) * up
            r32 = mx.gather_mm(a32, wd.swapaxes(-1, -2), rhs_indices=sidx, sorted_indices=True)[:, 0, :][inv].reshape(1, S, Kx, -1)
            mx.eval(r32)
            del wg, wd
            K.FLAGS["Y"] = False
            stock = inner(sw, x, indices)
            ynew = PF.y_call(sw, x, indices)
            mx.eval(stock, ynew)
            den = mx.abs(r32).mean().item()
            e_s = mx.abs(stock.astype(mx.float32) - r32).mean().item() / den
            e_y = mx.abs(ynew.astype(mx.float32) - r32).mean().item() / den
            e_sy = mx.abs(ynew.astype(mx.float32) - stock.astype(mx.float32)).mean().item() / den
            print(f"  mean abs error / mean abs of the float32 reference: stock {e_s:.2e}, stage Y {e_y:.2e}; "
                  f"stage Y vs stock {e_sy:.2e}", flush=True)
            tok_i = (order // Kx).astype(mx.uint32)
            ord_i = order.astype(mx.uint32)
            R = S * Kx
            ny = min(R, -(-R // 16) + E - 1)
            D, H = x.shape[-1], d.weight.shape[2] * 8
            kgu = PF._y_kernel("gu", E, 2 * H, D, H, f["gs"])
            kdn = PF._y_kernel("dn", E, D, H, H, d.group_size)
            ygu = lambda: kgu(inputs=[x2, f["w"], f["s"], f["b"], off, tok_i], grid=(32 * (H // (4 * PF.Y_TN)), ny, 1),  # noqa: E731
                              threadgroup=(32, 1, 1), output_shapes=[(R, H)], output_dtypes=[x.dtype])[0]
            yact = ygu()
            mx.eval(yact, tok_i, ord_i)
            ydn = lambda: kdn(inputs=[yact, d.weight, d.scales, d.biases, off, ord_i], grid=(32 * (D // (8 * PF.Y_TN)), ny, 1),  # noqa: E731
                              threadgroup=(32, 1, 1), output_shapes=[(1, S, Kx, D)], output_dtypes=[x.dtype])[0]
            fns = {"stock SwitchGLU call": lambda: inner(sw, x, indices), "stage Y call": lambda: PF.y_call(sw, x, indices),
                   "stage Y gate|up + SwiGLU kernel": ygu, "stage Y down kernel": ydn,
                   "stage Y gate|up, x rows already sorted": lambda: kgu(
                       inputs=[xs, f["w"], f["s"], f["b"], off, mx.arange(R, dtype=mx.uint32)], grid=(32 * (H // (4 * PF.Y_TN)), ny, 1),
                       threadgroup=(32, 1, 1), output_shapes=[(R, H)], output_dtypes=[x.dtype])[0],
                   "stage Y down, output left sorted": lambda: kdn(
                       inputs=[yact, d.weight, d.scales, d.biases, off, mx.arange(R, dtype=mx.uint32)], grid=(32 * (D // (8 * PF.Y_TN)), ny, 1),
                       threadgroup=(32, 1, 1), output_shapes=[(1, S, Kx, D)], output_dtypes=[x.dtype])[0],
                   "stage Y sort + offsets": lambda: (mx.argsort(flat), mx.searchsorted(sidx.astype(mx.int32), mx.arange(E, dtype=mx.int32))),
                   "lab direct gate|up, 16 x 32": lambda: gmma(xs, f["w"], f["s"], f["b"], off, f["gs"], 2, 32),
                   "lab direct down, 16 x 32": lambda: gmma(act, d.weight, d.scales, d.biases, off, d.group_size, 2, 32)}
            for fn in fns.values():
                mx.eval(fn())
            ts = {n: [] for n in fns}
            for _ in range(a.reps):
                for n, fn in fns.items():
                    t = time.perf_counter()
                    mx.eval(fn())
                    ts[n].append(time.perf_counter() - t)
            for n in fns:
                print(f"    {n:36s} {statistics.median(ts[n]) * 1e3:7.2f} ms", flush=True)
            continue
        for name, xin, w, s, b, gs, ref in (("gate|up", xs, f["w"], f["s"], f["b"], f["gs"], gu),
                                            ("down", act, d.weight, d.scales, d.biases, d.group_size, dn)):
            if a.direct:
                fns = {"stock gather_qmm": lambda: gq(xin, w, s, b, gs),
                       "rhs BM 32 BN 64 BK 32 WM 1 WN 2": lambda: rhs(xin, w, s, b, off, gs, 4, 32, 64, 32, 1, 2)}
                for tm, bn in ((2, 8), (2, 16), (2, 32), (2, 64), (1, 16), (1, 32), (1, 64), (4, 16), (4, 32), (8, 16)):
                    fns[f"direct, {8 * tm} rows x {bn} cols a simdgroup"] = (lambda tm=tm, bn=bn: gmma(xin, w, s, b, off, gs, tm, bn))
                err = {}
                for n in list(fns):
                    try:
                        y = fns[n]()
                        mx.eval(y)
                        dlt = mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))
                        err[n] = (dlt.max().item(), (dlt.mean() / mx.abs(ref.astype(mx.float32)).mean()).item())
                    except Exception as e:
                        print(f"    {n} does not build: {str(e).splitlines()[-1][:160]}", flush=True)
                        del fns[n]
                ts = {n: [] for n in fns}
                for _ in range(a.reps):
                    for n, fn in fns.items():
                        t = time.perf_counter()
                        mx.eval(fn())
                        ts[n].append(time.perf_counter() - t)
                macs = xin.shape[0] * w.shape[1] * xin.shape[1]
                print(f"  {name}: {xin.shape[0]} rows x {w.shape[1]} x {xin.shape[1]}", flush=True)
                for n in fns:
                    m = statistics.median(ts[n])
                    print(f"    {n:40s} {m * 1e3:7.2f} ms  {macs / m / 1e12:5.2f}e12 multiply-adds/s  max abs diff "
                          f"{err[n][0]:.4g}, mean abs diff / mean abs {err[n][1]:.2e}", flush=True)
                continue
            if a.split:
                import numpy as np
                o, r = np.array(off.tolist()), np.array(cnt.tolist())
                ia = np.concatenate([np.arange(o[e], o[e] + r[e] // 64 * 64) for e in range(E)]).astype(np.uint32)
                ib = np.concatenate([np.arange(o[e] + r[e] // 64 * 64, o[e] + r[e]) for e in range(E)]).astype(np.uint32)
                offa = mx.array(np.concatenate([[0], np.cumsum(r // 64 * 64)[:-1]]).astype(np.int32))
                offb = mx.array(np.concatenate([[0], np.cumsum(r % 64)[:-1]]).astype(np.int32))
                xa, xb = xin[mx.array(ia)], xin[mx.array(ib)]
                mx.eval(xa, xb, offa, offb)
                tb16 = int(np.sum(-(-(r % 64) // 16)))
                print(f"  {name}: {len(ia)} rows in {len(ia) // 64} full 64-row tiles, {len(ib)} rows left in "
                      f"{tb16} 16-row tiles (stock: {int(np.sum(-(-r // 16)))} 16-row tiles)", flush=True)
                fns = {"stock gather_qmm, all rows": lambda: gq(xin, w, s, b, gs),
                       "uniform BM 32 BN 64 WM 1 WN 2": lambda: rhs(xin, w, s, b, off, gs, 4, 32, 64, 32, 1, 2)}
                for va in ((64, 64, 32, 2, 2), (64, 32, 32, 2, 2), (64, 64, 64, 2, 2)):
                    fns["big rows, BM %d BN %d BK %d WM %d WN %d" % va] = (lambda v=va: rhs(xa, w, s, b, offa, gs, 4, *v))
                for vb in ((16, 32, 32, 1, 2), (16, 64, 32, 1, 2), (16, 64, 32, 2, 2), (16, 32, 32, 2, 2), (32, 64, 32, 1, 2),
                           (32, 64, 32, 2, 2)):
                    fns["left rows, BM %d BN %d BK %d WM %d WN %d" % vb] = (lambda v=vb: rhs(xb, w, s, b, offb, gs, 4, *v))
                for n in list(fns):
                    try:
                        mx.eval(fns[n]())
                    except Exception as e:
                        print(f"    {n} does not build: {str(e).splitlines()[-1][:120]}", flush=True)
                        del fns[n]
                ts = {n: [] for n in fns}
                for _ in range(a.reps):
                    for n, fn in fns.items():
                        t = time.perf_counter()
                        mx.eval(fn())
                        ts[n].append(time.perf_counter() - t)
                for n in fns:
                    print(f"    {n:40s} {statistics.median(ts[n]) * 1e3:7.2f} ms", flush=True)
                continue
            if a.parts:
                for v in ((16, 32, 32, 1, 2), (32, 64, 32, 1, 2)):
                    fns = {h or "full": (lambda h=h: rhs(xin, w, s, b, off, gs, 4, *v, hack=h)) for h in [None, *HACKS]}
                    for fn in fns.values():
                        mx.eval(fn())
                    ts = {n: [] for n in fns}
                    for _ in range(a.reps):
                        for n, fn in fns.items():
                            t = time.perf_counter()
                            mx.eval(fn())
                            ts[n].append(time.perf_counter() - t)
                    print(f"  {name}, BM %d BN %d BK %d WM %d WN %d: " % v
                          + "  ".join(f"{n} {statistics.median(ts[n]) * 1e3:.2f} ms" for n in fns), flush=True)
                continue
            fns = {"stock gather_qmm": lambda: gq(xin, w, s, b, gs)}
            for v in variants:
                fns["rhs BM %d BN %d BK %d WM %d WN %d" % v] = (lambda v=v: rhs(xin, w, s, b, off, gs, 4, *v))
            ok = {}
            for n in list(fns):
                try:
                    ok[n] = bits_equal(fns[n](), ref)
                except Exception as e:  # a tile size mlx's classes do not accept
                    print(f"  {name}: {n} does not build: {str(e).splitlines()[-1][:120]}", flush=True)
                    del fns[n]
            ts = {n: [] for n in fns}
            for _ in range(a.reps):
                for n, fn in fns.items():
                    t = time.perf_counter()
                    mx.eval(fn())
                    ts[n].append(time.perf_counter() - t)
            macs = xin.shape[0] * w.shape[1] * xin.shape[1]
            print(f"  {name}: {xin.shape[0]} rows x {w.shape[1]} x {xin.shape[1]}", flush=True)
            for n in fns:
                m = statistics.median(ts[n])
                print(f"    {n:32s} {m * 1e3:7.2f} ms  {macs / m / 1e12:5.2f}e12 multiply-adds/s  "
                      f"{'bitwise equal' if ok[n] else 'DIFFERS'}", flush=True)


if __name__ == "__main__":
    main()
