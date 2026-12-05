"""Prefill stages for the Qwen4 port: the experts, every dense quantized matmul and the Gated DeltaNet recurrence
of a prompt chunk (README, "Prefill: two stages" and "Bitwise against unpatched mlx-lm").

  stage Y (float)  the experts: gate|up + SwiGLU and the down projection as two kernels that do mlx's 8 x 8 block
                   multiply straight from the packed 4-bit weights, one simdgroup per tile of 16 sorted rows of
                   one expert. Replaces sort + row gather + gather_qmm + SwiGLU + gather_qmm + unsort.
  stage Q (exact)  every dense quantized matmul (Gated DeltaNet in/out, attention, shared expert, mixers) as
                   mx.dequantize + mlx's float matmul, where that is bitwise mx.quantized_matmul. No Metal of ours.

  stage T (exact)  the Gated DeltaNet recurrence of a chunk in another thread layout than mlx-lm's kernel, with
                   the same sums (probes/gdn_lab.py): 3.5 against 9.1 ms a layer at 2048 tokens.
  stage U (exact)  the Gated DeltaNet glue before and after the recurrence in two kernels. No gain in the model
                   (README); left off by the benchmarks.
  stage Z (exact)  the experts of a long chunk on mlx's own sorted gather kernel, compiled on 32 x 64 tiles.
Stages H and K (the n-gram kernels and the combine and mixer-tail kernels on a chunk) reuse decode kernels and
live in qwen4_kernels.py.

Why Y and Q (measured 2026-12-05 on the M1 Max; probes/expert_lab.py, probes/qmm_lab.py, results/qmm_lab_*.log):
  - mlx's sorted gather matmul runs 16 x 32 tiles on every GPU before the M5 (quantized.cpp: "TODO: Tune the block
    sizes"). 25 to 38% of its time is unpacking the 4-bit weights into threadgroup memory once per 16 rows, and
    real routing is uneven (at 2048 tokens most experts get under 16 of the 16384 rows), so bigger tiles mostly
    pad. mlx has a second multiply for 3 to 16 rows (affine_qmv_mma) that reads the packed weights straight into
    the block multiply with no threadgroup tile; stage Y is that kernel per expert tile, with the row gather,
    SwiGLU and the unsort folded in.
  - Stage Y's sums differ from the stock path's in two ways, both inherited from affine_qmv_mma: the unpacked
    weight is not rounded to bf16 before the multiply (the stock tile loader rounds it), and the 128 inputs of a
    block are summed in a strided order. mlx itself switches between the two kernels by row count, so stock output
    already depends on this. probes/expert_lab.py --stage-y measures both against a float32 reference on real
    layers (stage Y is the closer one), kl_check_prefill.py and probes/greedy_divergence.py the model's output.
  - mlx's batched quantized matmul (qmm_t, 32 x 32 tiles before the M5) runs at 2.8e12 multiply-adds a second on
    Gated DeltaNet's shapes at 2048 rows, its float matmul at 3.9e12, and dequantizing the weight first costs
    3% of that: 3.8e12 in all, bitwise the same result. A float copy of the weights is not kept (2 bytes a weight).
    Built and not kept (probes/lab_kernels.py): mlx's qmm_t on 64 x 64 tiles (bitwise, 3.15e12) and a dense
    direct-load kernel in stage Y's layout (8-bit: slower than stock; 4-bit: 3.25e12, not bitwise).

Stage Y builds on Metal source the installed mlx ships as headers (its 8 x 8 fragment class and row-tile scheduler),
and stage Q is bitwise only where neither of mlx's two matmuls takes a special route (q_ok()). selftest() runs each
against the stock op on the real weights before patch() turns it on, so an mlx whose headers or dispatch moved is
caught at load; check_prefill_real.py sweeps stage Q over every weight shape and row count.
"""
import pathlib

import mlx.core as mx

INC = pathlib.Path(mx.__file__).parent / "include" / "mlx" / "backend" / "metal" / "kernels"
_hdr = {}
_kern = {}


def _txt(rel):
    return "\n".join(l for l in (INC / rel).read_text().splitlines()
                     if not l.startswith('#include "mlx/') and not l.startswith("#pragma once"))


def steel_header():
    """mlx's steel block-multiply classes (loader, 8 x 8 fragments, BlockMMA) as one header."""
    if "steel" not in _hdr:
        parts = ["steel/defines.h", "steel/utils/type_traits.h", "steel/utils/integral_constant.h", "steel/utils.h",
                 "steel/gemm/transforms.h", "steel/gemm/loader.h", "steel/gemm/mma.h"]
        _hdr["steel"] = "\n".join(_txt(p) for p in parts)
    return _hdr["steel"]


# ------------------------------------------------------------------------------------------------ stage Q
# A dense quantized matmul of a prompt chunk as dequantize + mlx's float matmul. Both round the weight to bf16 and
# sum 8 columns at a time in the same order, so the result is bitwise mx.quantized_matmul's, except where one of
# the two ops takes another route: each splits its sum over K into partitions for small outputs (by its own
# rule), and the float matmul is a matrix-vector kernel for one output. Those calls stay stock.
Q_MIN_ROWS = 256           # below this the dequantize costs more than the float matmul saves
Q_MIN_OUT = 32             # outputs (weight rows)
Q_MAX_WEIGHTS = 1 << 26    # the dequantized copy is transient, 2 bytes a weight (the vocabulary head stays stock)


def _q_same_route(M, N, K):
    """False where mlx 0.32 sums differently in the two ops (quantized.cpp qmm_splitk, matmul.cpp "Split K
    specialization"): the quantized matmul splits K when its 32 x 32 tiles number 256 or fewer, the float matmul
    when K >= max(M, N) and its 16 x 16 tiles number 2048 or fewer (1024 on the smaller GPUs)."""
    quant_split = -(-M // 32) * -(-N // 32) <= 256
    float_split = K >= max(M, N) and -(-M // 16) * -(-N // 16) <= 2048
    return not (quant_split or float_split)


def q_ok(x, w, sc, bi, gs, bits):
    if not (x.ndim == 3 and x.shape[0] == 1 and x.shape[1] >= Q_MIN_ROWS and x.dtype == mx.bfloat16 and w.ndim == 2
            and bi is not None and sc.dtype == mx.bfloat16 and bi.dtype == mx.bfloat16 and w.dtype == mx.uint32):
        return False
    M, K, N = x.shape[1], x.shape[2], w.shape[0]
    return N >= Q_MIN_OUT and N * K <= Q_MAX_WEIGHTS and _q_same_route(M, N, K)


def q_mm(x, w, sc, bi, gs, bits):
    """x [1, M, K] bf16 @ dequantized(w [N, K])^T -> [1, M, N], bitwise mx.quantized_matmul where q_ok()."""
    return x @ mx.dequantize(w, sc, bi, group_size=gs, bits=bits).T


def q_min_rows(N, K):
    """The smallest row count q_ok() accepts for an [N, K] weight, or None if it accepts none."""
    if N < Q_MIN_OUT or N * K > Q_MAX_WEIGHTS:
        return None
    M = Q_MIN_ROWS
    while not _q_same_route(M, N, K):
        M += 1
    return M


# ------------------------------------------------------------------------------------------------ stage Y
# One simdgroup computes TM x 8 sorted rows of one expert against 8 * TN weight rows, as mlx's affine_qmv_mma does
# for a whole (small) input: lane (fm, fn) of the 8 x 8 fragment layout reads 32 packed weights of row fm at
# columns 16 fn .. 16 fn + 31 of each 128-column block and 16 inputs of rows fn, fn + 1 at columns 16 fm ..
# 16 fm + 15, so the 16 block multiplies of a 128-column block take the columns in the strided order f, 16 + f,
# .., 112 + f. A tile with 8 rows or fewer runs the loop with one row fragment. No threadgroup memory, no barrier.
_Y_HDR = """
constant constexpr int TM = 2;       // row fragments per simdgroup: 16 rows a tile
constant constexpr int TN = {TN};    // weight-row fragments per simdgroup
constant constexpr int K = {K};      // input size
constant constexpr int N = {N};      // weight rows per expert
constant constexpr int E = {E};      // experts
constant constexpr int GS = {GS};    // quantization group size
constant constexpr int H = {H};      // gate|up: expert hidden size (gate rows 0.., up rows H..)
"""
_Y_TILE = r"""
  using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;
  using frag_t = Frag::frag_type;
  const uint lane = thread_index_in_simdgroup;
  int row, group;
  short rows;
  if (!schedule_row_tile<8 * TM>(off, E, ridx_shape[0], threadgroup_position_in_grid.y, lane, row, group, rows)) {
    return;
  }
  const short2 coord = Frag::get_coord(lane);
  const short fn = coord.x;
  const short fm = coord.y;
  const int row_bytes = K / 2;
  const int row_scales = K / GS;
  // Everything that depends on the tile is added to the three base pointers here, once: inside the column loop
  // only compile-time offsets are left. (Computing the weight row inside the loop cost 25 to 40%, 2026-12-05.)
  const int64_t wrow = int64_t(group) * N + col + fm;
  const device uint8_t* wl = (const device uint8_t*)w + wrow * row_bytes + 8 * fn;
  const device bfloat16_t* scp = sc + wrow * row_scales + 16 * fn / GS;
  const device bfloat16_t* bip = bi + wrow * row_scales + 16 * fn / GS;
  bool live[TM][2];
  uint src[TM][2];
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) {
      live[mt][j] = 8 * mt + fn + j < rows;
      src[mt][j] = live[mt][j] ? ridx[row + 8 * mt + fn + j] : 0u;
    }
  }
Y_XSETUP
  frag_t C[TN][TM];
  STEEL_PRAGMA_UNROLL
  for (short t = 0; t < TN; t++) {
    STEEL_PRAGMA_UNROLL
    for (short mt = 0; mt < TM; mt++) C[t][mt] = frag_t(0);
  }
Y_LOOP_HERE
"""
# The column loop, once for a tile with both row fragments and once for a tile of 8 rows or fewer. The choice is
# made once per tile, outside the loop.
_Y_LOOP = r"""
  for (int k = 0; k < K; k += 128) {
    vec<bfloat16_t, 8> xs[TMA][2][2];
    STEEL_PRAGMA_UNROLL
    for (short mt = 0; mt < TMA; mt++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 2; j++) {
        const device bfloat16_t* xr = XPTR(mt, j) + k;
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          xs[mt][j][h] = live[mt][j] ? *(const device vec<bfloat16_t, 8>*)(xr + 8 * h) : vec<bfloat16_t, 8>(0);
        }
      }
    }
    uint ws[TN][4];
    float scl[TN];
    float bsl[TN];
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      const uint4 v = *(const device uint4*)(wl + WOFF(t) * int64_t(row_bytes) + k / 2);
      ws[t][0] = v.x; ws[t][1] = v.y; ws[t][2] = v.z; ws[t][3] = v.w;
      const int64_t si = WOFF(t) * int64_t(row_scales) + k / GS;
      scl[t] = float(scp[si]);
      bsl[t] = float(bip[si]);
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < 4; g++) {
      frag_t b[4][TMA];
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; i++) {
        const short f = 4 * g + i;
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TMA; mt++) {
          b[i][mt] = frag_t(float(xs[mt][0][f / 8][f % 8]), float(xs[mt][1][f / 8][f % 8]));
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t++) {
        // The lane's values 4g .. 4g + 3 and 16 + 4g .. 16 + 4g + 3, one in each half of q.
        const uint lo = ws[t][g / 2];
        const uint hi = ws[t][2 + g / 2];
        const uint q = (g % 2) == 0 ? (lo & 0xffff) | (hi << 16) : (lo >> 16) | (hi & 0xffff0000);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; i++) {
          // With 0x6400 set each half reads as the half float 1024 + code, and taking 1024 off again is exact.
          const half2 v = as_type<half2>(((q >> (4 * i)) & 0x000f000f) | 0x64006400) - half2(1024.0h);
          frag_t a(fma(float(v.x), scl[t], bsl[t]), fma(float(v.y), scl[t], bsl[t]));
          STEEL_PRAGMA_UNROLL
          for (short mt = 0; mt < TMA; mt++) Frag::mma(C[t][mt], a, b[i][mt], C[t][mt]);
        }
      }
    }
  }
"""
_Y_TILE = _Y_TILE.replace("Y_LOOP_HERE\n", "  if (rows > 8) {" + _Y_LOOP.replace("TMA", "2") + "  } else {"
                          + _Y_LOOP.replace("TMA", "1") + "  }\n")
# gate|up + SwiGLU: x [S, K] unsorted, ridx [R] = the token of each sorted row; out [R, H] in sorted order.
# Weight-row fragments 0 .. TN/2 - 1 are gate rows col .., fragments TN/2 .. are the up rows H further.
_YGU_SRC = (r"""
  const int col = threadgroup_position_in_grid.x * (4 * TN);
#define XPTR(mt, j) xp[mt][j]
#define WOFF(t) ((t) < TN / 2 ? 8 * (t) : H + 8 * ((t) - TN / 2))
""" + _Y_TILE.replace("Y_XSETUP", r"""  const device bfloat16_t* xp[TM][2];
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) xp[mt][j] = x + int64_t(src[mt][j]) * K + 16 * fm;
  }""") + r"""
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) {
      if (live[mt][j]) {
        device bfloat16_t* yr = out + int64_t(row + 8 * mt + fn + j) * H + col + fm;
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN / 2; t++) {   // nn.silu(gate) * up, every bf16 op rounded once as mlx's are
          const bfloat16_t gb = static_cast<bfloat16_t>(C[t][mt][j]);
          const bfloat16_t ub = static_cast<bfloat16_t>(C[TN / 2 + t][mt][j]);
          const float sg = static_cast<float>(SigmoidOp{}(gb));
          const float si = static_cast<float>(static_cast<bfloat16_t>(static_cast<float>(gb) * sg));
          yr[8 * t] = static_cast<bfloat16_t>(si * static_cast<float>(ub));
        }
      }
    }
  }
#undef XPTR
#undef WOFF
""")
# down: x [R, K] in sorted order, ridx [R] = where each sorted row goes in the output (token * picks + pick).
_YDN_SRC = (r"""
  const int col = threadgroup_position_in_grid.x * (8 * TN);
#define XPTR(mt, j) (xp + (8 * (mt) + (j)) * int64_t(K))
#define WOFF(t) (8 * (t))
""" + _Y_TILE.replace("Y_XSETUP", "  const device bfloat16_t* xp = x + int64_t(row + fn) * K + 16 * fm;") + r"""
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) {
      if (live[mt][j]) {
        device bfloat16_t* yr = out + int64_t(src[mt][j]) * N + col + fm;
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; t++) yr[8 * t] = static_cast<bfloat16_t>(C[t][mt][j]);
      }
    }
  }
#undef XPTR
#undef WOFF
""")
Y_TN = 4          # weight-row fragments per simdgroup (8 fragments of accumulators with TM = 2; 16 do not fit)
Y_MIN_ROWS = 64   # SwitchGLU sorts from this many (token, expert) rows up; below, the stock path


def y_static(sw):
    ok = getattr(sw, "_y_ok", None)
    if ok is None:
        f, d = getattr(sw, "_fused_gu", None), sw.down_proj
        if f is None:
            return False  # not fused (yet): do not cache
        ok = False
        if type(d).__name__ == "QuantizedSwitchLinear" and "bias" not in d:
            D, H = f["w"].shape[2] * 8, d.weight.shape[2] * 8
            ok = bool(f["bits"] == 4 and d.bits == 4 and f["mode"] == "affine" and d.mode == "affine"
                      and f["b"] is not None and d.get("biases") is not None
                      and f["s"].dtype == mx.bfloat16 and d.scales.dtype == mx.bfloat16
                      and f["w"].dtype == mx.uint32 and d.weight.dtype == mx.uint32
                      and f["w"].shape[1] == 2 * H and d.weight.shape[1] == D and D % 128 == 0 and H % 128 == 0
                      and f["gs"] in (32, 64, 128) and d.group_size in (32, 64, 128)
                      and H % (4 * Y_TN) == 0 and D % (8 * Y_TN) == 0)
        sw._y_ok = ok
    return ok


def y_ok(sw, x, indices):
    return (y_static(sw) and x.ndim == 3 and x.shape[0] == 1 and x.dtype == mx.bfloat16 and indices.ndim == 3
            and indices.size >= Y_MIN_ROWS)


def _y_kernel(which, E, N, K, H, gs):
    key = ("y", which, E, N, K, H, gs, Y_TN)
    if key not in _kern:
        import gdn_kernel_a
        hdr = steel_header() + gdn_kernel_a.HDR_OPS + _Y_HDR.format(TN=Y_TN, K=K, N=N, E=E, GS=gs, H=H)
        _kern[key] = mx.fast.metal_kernel(
            name=f"qwen4_prefill_expert_{which}_{E}_{N}_{K}_{H}_{gs}_{Y_TN}", input_names=["x", "w", "sc", "bi", "off", "ridx"],
            output_names=["out"], source=_YGU_SRC if which == "gu" else _YDN_SRC, header=hdr)
    return _kern[key]


def y_call(sw, x, indices):
    """x [1, S, D] bf16, indices [1, S, picks] -> the picked experts' outputs [1, S, picks, D] (SwitchGLU)."""
    f, d = sw._fused_gu, sw.down_proj
    S, P = indices.shape[1], indices.shape[2]
    D, H, E = x.shape[-1], d.weight.shape[2] * 8, d.weight.shape[0]
    R = S * P
    flat = mx.stop_gradient(indices).reshape(-1)
    order = mx.argsort(flat).astype(mx.uint32)
    off = mx.searchsorted(flat[order].astype(mx.int32), mx.arange(E, dtype=mx.int32)).astype(mx.int32)
    ny = min(R, -(-R // 16) + E - 1)  # upper bound on the row tiles, as mlx's gather_qmm_rhs dispatch
    (act,) = _y_kernel("gu", E, 2 * H, D, H, f["gs"])(
        inputs=[x.reshape(S, D), f["w"], f["s"], f["b"], off, order // P], grid=(32 * (H // (4 * Y_TN)), ny, 1),
        threadgroup=(32, 1, 1), output_shapes=[(R, H)], output_dtypes=[x.dtype])
    (out,) = _y_kernel("dn", E, D, H, H, d.group_size)(
        inputs=[act, d.weight, d.scales, d.biases, off, order], grid=(32 * (D // (8 * Y_TN)), ny, 1),
        threadgroup=(32, 1, 1), output_shapes=[(1, S, P, D)], output_dtypes=[x.dtype])
    return out


# ------------------------------------------------------------------------------------------------ stage Z
# The experts of a prompt chunk with unpatched mlx-lm's bits: mlx's own sorted gather kernel
# (affine_gather_qmm_rhs, taken from the installed quantized.h) on bigger tiles. mlx runs it on 16 rows x 32
# outputs a threadgroup on every GPU before the M5 ("TODO: Tune the block sizes"); the tile size does not change
# any output's sum (the weight rounded to bf16, 8 input columns at a time, in order), so 32 x 64 gives the same
# bits and unpacks each weight for twice the rows. Measured 2026-12-05 on real layers (probes/expert_lab.py): 12 to
# 16% less time on the two matmuls. Stage Y is faster (33%) and not bitwise; the exact profile uses this one.
Z_TILE = (32, 64, 32, 1, 2)   # rows, outputs and input columns per step of a threadgroup; simdgroups WM x WN
# Every expert's last tile is padded, so 32-row tiles lose when experts hold few rows. Prompt forward with the
# stage against without (ab_prefill.py, 256 experts, 8 picks a token, 2026-12-05): 300 tokens x0.92, 512 x0.96,
# 700 x0.98, 1024 x1.01, 1400 x1.035, 2048 x1.05. On from 40 rows per expert on average (1280 tokens here);
# mlx's own kernel needs 4.
Z_MIN_ROWS_PER_EXPERT = 40


def _z_header():
    """mlx's quantized.h up to its first kernel (loaders and block multiply) plus the body of
    affine_gather_qmm_rhs as a plain function that takes its two threadgroup tiles as arguments."""
    if "z" not in _hdr:
        import re
        full = _txt("quantized.h")
        q = full[: full.index("[[kernel]]")]
        q = q[: q.rindex("template <")]
        for n in ("align_M", "align_N", "align_K"):
            q, c = re.subn(rf"constant bool {n} \[\[function_constant\(\d+\)\]\];",
                           f"static constant constexpr const bool {n} = true;", q)
            assert c == 1, n
        q = re.sub(r"const constant int& (\w+)([,)])", r"const int \1\2", q)
        at = full.index("[[kernel]] void affine_gather_qmm_rhs(")
        a, b = full.rindex("template <", 0, at), full.index("template <", at)
        body = full[a:b].replace("[[kernel]] void affine_gather_qmm_rhs(",
                                 "METAL_FUNC void qwen4_gather_qmm_rhs(\n    threadgroup T* Xs,\n    threadgroup T* Ws,")
        body = re.sub(r"\s*\[\[buffer\(\d+\)\]\]", "", body)
        body = re.sub(r"const constant int& (\w+)", r"const int \1", body)
        body, c1 = re.subn(r"\n\s*threadgroup T Xs\[[^;]*;", "", body)
        body, c2 = re.subn(r"\n\s*threadgroup T Ws\[[^;]*;", "", body)
        assert c1 == 1 and c2 == 1, (c1, c2)
        _hdr["z"] = steel_header() + "\n" + _txt("quantized_utils.h") + "\n" + q + "\n" + body
    return _hdr["z"]


def z_gather(x, w, sc, bi, off, gs, bits):
    """x [R, K] bf16 with rows sorted by expert, w [E, N, K packed], off [E] int32 = first row of each expert
    -> [R, N], bitwise mx.gather_qmm(..., sorted_indices=True)."""
    BM, BN, BK, WM, WN = Z_TILE
    R, Kd = x.shape
    E, N = w.shape[0], w.shape[1]
    key = ("z", E, N, Kd, gs, bits)
    if key not in _kern:
        src = f"""
  threadgroup bfloat16_t Xs[{BM} * ({BK} + 8)];
  threadgroup bfloat16_t Ws[{BN} * ({BK} + 8)];
  qwen4_gather_qmm_rhs<bfloat16_t, {gs}, {bits}, false, true, {BM}, {BN}, {BK}, {WM}, {WN}>(
      Xs, Ws, x, (const device uint32_t*)w, sc, bi, (const device int32_t*)off, out, x_shape[0], {N}, {Kd}, {E},
      threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""
        _kern[key] = mx.fast.metal_kernel(name=f"qwen4_prefill_gather_{E}_{N}_{Kd}_{gs}_{bits}",
                                          input_names=["x", "w", "sc", "bi", "off"], output_names=["out"], source=src,
                                          header=_z_header())
    ny = min(R, -(-R // BM) + E - 1)
    return _kern[key](inputs=[x, w, sc, bi, off], grid=(32 * -(-N // BN), WN * ny, WM), threadgroup=(32, WN, WM),
                      output_shapes=[(R, N)], output_dtypes=[x.dtype])[0]


def z_static(sw):
    ok = getattr(sw, "_z_ok", None)
    if ok is None:
        f, d = getattr(sw, "_fused_gu", None), sw.down_proj
        if f is None:
            return False  # not fused (yet): do not cache
        ok = False
        if type(d).__name__ == "QuantizedSwitchLinear" and "bias" not in d:
            BN, BK = Z_TILE[1], Z_TILE[2]
            D, H = f["w"].shape[2] * 32 // f["bits"], d.weight.shape[2] * 32 // d.bits
            ok = bool(f["bits"] == 4 and d.bits == 4 and f["mode"] == "affine" and d.mode == "affine"
                      and f["b"] is not None and d.get("biases") is not None
                      and f["s"].dtype == mx.bfloat16 and d.scales.dtype == mx.bfloat16
                      and f["w"].dtype == mx.uint32 and d.weight.dtype == mx.uint32
                      and f["w"].shape[1] == 2 * H and d.weight.shape[1] == D
                      and (2 * H) % BN == 0 and D % BN == 0 and D % BK == 0 and H % BK == 0
                      and D % f["gs"] == 0 and H % d.group_size == 0)
        sw._z_ok = ok
    return ok


def z_ok(sw, x, indices):
    """mlx runs its sorted gather kernel from 16 rows and 4 rows per expert on average (quantized.cpp,
    GatherQMM::eval_gpu: "B >= 16 && right_sorted_ && B / E >= 4"); below that it multiplies row by row, with
    other sums, and the call stays stock (the load test found this at 64 rows, 2026-12-05)."""
    if not (z_static(sw) and x.ndim == 3 and x.shape[0] == 1 and x.dtype == mx.bfloat16 and indices.ndim == 3
            and mx.default_device() == mx.gpu):
        return False
    R, E = indices.size, sw.down_proj.weight.shape[0]
    return R >= max(16, Y_MIN_ROWS) and R // E >= Z_MIN_ROWS_PER_EXPERT


def z_call(sw, x, indices):
    """x [1, S, D] bf16, indices [1, S, picks] -> the picked experts' outputs [1, S, picks, D]: SwitchGLU's sorted
    path (sort by expert, gather rows, gate|up, SwiGLU, down, unsort) with the two matmuls on stage Z's tiles."""
    f, d = sw._fused_gu, sw.down_proj
    S, P = indices.shape[1], indices.shape[2]
    E = d.weight.shape[0]
    flat = mx.stop_gradient(indices).flatten()
    order = mx.argsort(flat)
    off = mx.searchsorted(flat[order].astype(mx.int32), mx.arange(E, dtype=mx.int32)).astype(mx.int32)
    gu = z_gather(x.reshape(S, -1)[order // P], f["w"], f["s"], f["b"], off, f["gs"], f["bits"])
    g, u = mx.split(gu, f["offs"], axis=-1)
    out = z_gather(sw.activation(u, g), d.weight, d.scales, d.biases, off, d.group_size, d.bits)
    return out[mx.argsort(order)].reshape(1, S, P, -1)


# ------------------------------------------------------------------------------------------------ stage T
# The Gated DeltaNet recurrence over a prompt chunk: mlx-lm's kernel (mlx_lm/kernels/gated_delta.py) in another
# thread layout. Its sums are fixed by construction: chains of 4 neighbouring key columns, then a butterfly over
# the 32 chains of a value row. Any layout that keeps those chains and that butterfly gives the same bits, so the
# layout is free. mlx-lm's packed layout keeps 32 state values of one row per lane in one array; on the M1 Max
# that array does not stay in registers and the kernel is slower than the one it replaced (probes/gdn_lab.py).
# Here a lane holds VPL = 128 / LR neighbouring key columns of R value rows, each row in an array of its own.
_T_SRC_HEAD = r"""
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        auto lane = thread_index_in_simdgroup;
        auto lir = lane & (LR - 1);
        const int base = (thread_position_in_grid.y * (32 / LR) + lane / LR) * R;
        auto q_ = q + (b_idx * T * Hk + hk_idx) * Dk + lir * VPL;
        auto k_ = k + (b_idx * T * Hk + hk_idx) * Dk + lir * VPL;
        auto v_ = v + (b_idx * T * Hv + hv_idx) * Dv;
        auto y_ = y + (b_idx * T * Hv + hv_idx) * Dv;
        auto i_state = state_in + n * Dv * Dk + lir * VPL;
        auto o_state = state_out + n * Dv * Dk + lir * VPL;
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;
"""
_t_kernels = {}
# (lanes per row block, rows per lane, simd_sum for the butterfly). 8 x 2: 16 key columns of 2 rows per lane, 8 rows
# per simdgroup. probes/gdn_lab.py on the M1 Max, 2048 tokens, 2026-12-05: 3.5 ms a layer against 9.1 ms for
# mlx-lm's packed kernel and 6.9 ms for its first one; 4x1 4.2, 16x4 4.1, 16x2 4.8, 4x2 8.2, 2x1 52.
T_LAYOUT = (8, 2, False)
T_MIN_TOKENS = 17          # shorter calls are decode or MTP verify: stage A's kernel, or stock


def _t_pairs(terms):
    while len(terms) > 1:
        terms = [f"({terms[i]} + {terms[i + 1]})" for i in range(0, len(terms), 2)]
    return terms[0]


def _t_source(Lr, R, simd, joined):
    vpl, parts = 128 // Lr, 32 // Lr
    levels = Lr.bit_length() - 1

    def s(r, i):
        return f"s[{r * vpl} + {i}]" if joined else f"s{r}[{i}]"

    def reduce(name):
        if simd:
            return f"            {name} = simd_sum({name});\n"
        return "".join(f"            {name} += simd_shuffle_xor({name}, {1 << j});\n" for j in range(levels))

    src = _T_SRC_HEAD
    if joined:
        src += f"        float s[{R * vpl}];\n"
    for r in range(R):
        # A row past the end (the last simdgroup, when the rows per simdgroup do not divide Dv) reads row 0 and
        # writes nothing.
        src += f"        const bool ok{r} = base + {r} < Dv;\n        const int row{r} = ok{r} ? base + {r} : 0;\n"
        if not joined:
            src += f"        float s{r}[VPL];\n"
        src += f"        for (int i = 0; i < VPL; ++i) {s(r, 'i')} = static_cast<float>(i_state[row{r} * Dk + i]);\n"
    src += """        for (int t = 0; t < T; ++t) {
          const float gt = static_cast<float>(g_[hv_idx]);
          const float bt = static_cast<float>(beta_[hv_idx]);
          float kk[VPL];
          float qq[VPL];
          for (int i = 0; i < VPL; ++i) { kk[i] = static_cast<float>(k_[i]); qq[i] = static_cast<float>(q_[i]); }
"""
    for r in range(R):
        src += "          {\n            float part[PARTS];\n"
        src += f"""            for (int pb = 0; pb < PARTS; ++pb) {{
              float acc = 0.0f;
              for (int i = 0; i < 4; ++i) {{
                const int e = pb * 4 + i;
                {s(r, 'e')} = {s(r, 'e')} * gt;
                acc += {s(r, 'e')} * kk[e];
              }}
              part[pb] = acc;
            }}
            float kv_mem = {_t_pairs([f'part[{j}]' for j in range(parts)])};
{reduce('kv_mem')}            const float delta = (static_cast<float>(v_[row{r}]) - kv_mem) * bt;
            for (int pb = 0; pb < PARTS; ++pb) {{
              float acc = 0.0f;
              for (int i = 0; i < 4; ++i) {{
                const int e = pb * 4 + i;
                {s(r, 'e')} = {s(r, 'e')} + kk[e] * delta;
                acc += {s(r, 'e')} * qq[e];
              }}
              part[pb] = acc;
            }}
            float out = {_t_pairs([f'part[{j}]' for j in range(parts)])};
{reduce('out')}            if (lir == 0 && ok{r}) y_[row{r}] = static_cast<InT>(out);
          }}
"""
    src += "          q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y_ += Hv * Dv; g_ += Hv; beta_ += Hv;\n        }\n"
    for r in range(R):
        src += (f"        if (ok{r}) for (int i = 0; i < VPL; ++i) "
                f"o_state[row{r} * Dk + i] = static_cast<StT>({s(r, 'i')});\n")
    return src


def t_ok(q, k, v, g, beta, state, mask=None):
    """The calls mlx-lm's packed kernel takes (scalar gate, no mask, Dk = 128, float32 gate and state), from
    T_MIN_TOKENS tokens up."""
    return (mask is None and g.ndim == 3 and beta.ndim == 3 and k.ndim == 4 and k.shape[-1] == 128
            and k.shape[1] >= T_MIN_TOKENS and v.shape[2] % k.shape[2] == 0 and g.dtype == mx.float32
            and state.dtype == mx.float32 and q.dtype == k.dtype == v.dtype)


def t_recur(q, k, v, g, beta, state, Lr=None, R=None, simd=None, joined=False, tgy=None):
    """q, k [B, T, Hk, 128], v [B, T, Hv, Dv], g, beta [B, T, Hv] f32, state [B, Hv, Dv, 128] f32 ->
    (y [B, T, Hv, Dv] in v's dtype, new state): bitwise mlx_lm.kernels.gated_delta.gated_delta_kernel."""
    if Lr is None:
        Lr, R, simd = T_LAYOUT
    assert Lr in (1, 2, 4, 8, 16, 32) and (not simd or Lr == 32) and k.shape[-1] == 128
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    key = (Lr, R, bool(simd), bool(joined))
    if key not in _t_kernels:
        hdr = "".join(f"constant constexpr int {n} = {val};\n" for n, val in
                      {"LR": Lr, "R": R, "VPL": 128 // Lr, "PARTS": 32 // Lr}.items())
        _t_kernels[key] = mx.fast.metal_kernel(
            name=f"qwen4_gdn_recur_{Lr}_{R}_{int(bool(simd))}_{int(bool(joined))}",
            input_names=["q", "k", "v", "g", "beta", "state_in", "T"], output_names=["y", "state_out"],
            source=_t_source(Lr, R, simd, joined), header=hdr)
    rows = 32 // Lr * R
    return _t_kernels[key](
        inputs=[q, k, v, g, beta, state, T],
        template=[("InT", v.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, -(-Dv // rows), B * Hv), threadgroup=(32, tgy or 1, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape], output_dtypes=[v.dtype, state.dtype])


# ------------------------------------------------------------------------------------------------ stage U
# Gated DeltaNet around the recurrence, for a prompt chunk, in two kernels (stock: where, concatenate, conv1d, silu,
# split, two rms_norms with scalar multiplies, sigmoid, compute_g before it; rms_norm, sigmoid, multiply, cast
# after it; about 4 ms a layer at 2048 tokens against 3.5 ms for the recurrence itself). The arithmetic is kernel
# A's (gdn_kernel_a.py), which does the same for one decode token: every bf16 op rounded as mlx's own kernels do.
#   UP  one simdgroup per (token, row of 128 channels): the depthwise conv over [conv state; projections] + SiLU
#       for its 4 channels per lane; a q or k row is then L2-normalized and scaled; one more row per token holds
#       beta = sigmoid(b) and g = exp(-exp(A_log) * softplus(a + dt_bias)) for the value heads.
#   UN  one simdgroup per (token, value head): RMSNormGated of the recurrence output with the z gate.
_UP_SRC = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint row = thread_position_in_grid.y;
  const uint r = thread_position_in_grid.z;   // token
  if (row == 2 * HK + HV) {
    if (lane < HV) {
      beta[r * HV + lane] = SigmoidOp{}(bv[r * HV + lane]);
      const float ea = metal::precise::exp(static_cast<float>(A_log[lane]));
      const bfloat16_t apb = av[r * HV + lane] + dt_bias[lane];
      const bfloat16_t sp = LogAddExpOp{}(apb, bfloat16_t(0));
      const float nea = -ea;
      g[r * HV + lane] = metal::precise::exp(nea * static_cast<float>(sp));
    }
    return;
  }
  uint ch0;
  if (row < HK) ch0 = row * DK;
  else if (row < 2 * HK) ch0 = KEY + (row - HK) * DK;
  else ch0 = 2 * KEY + (row - 2 * HK) * DV;
  ch0 += lane * 4;
  bfloat16_t vals[4];
  for (int i = 0; i < 4; ++i) {
    const uint ch = ch0 + i;
    // Taps 0..3 read rows r .. r + 3 of [3 rows of conv state; the projections of this chunk].
    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) {
      const uint t = r + j;
      const bfloat16_t sv = (t < 3) ? cst[t * CONV + ch] : proj[(t - 3) * PW + ch];
      acc += float(cw[ch * 4 + j]) * float(sv);
    }
    const bfloat16_t c = static_cast<bfloat16_t>(acc);
    vals[i] = c * SigmoidOp{}(c);
  }
  if (row < 2 * HK) {
    float a2 = 0.0f;
    for (int i = 0; i < 4; ++i) { float xi = vals[i]; a2 += xi * xi; }
    a2 = simd_sum(a2);
    const float red = metal::precise::rsqrt(a2 / DK + QK_EPS);
    for (int i = 0; i < 4; ++i) {
      const bfloat16_t t = static_cast<bfloat16_t>(float(vals[i]) * red);
      if (row < HK) q[(r * HK + row) * DK + lane * 4 + i] = static_cast<bfloat16_t>(Q_SCALE) * t;
      else k[(r * HK + row - HK) * DK + lane * 4 + i] = static_cast<bfloat16_t>(K_SCALE) * t;
    }
  } else {
    for (int i = 0; i < 4; ++i) v[(r * HV + row - 2 * HK) * DV + lane * 4 + i] = vals[i];
  }
"""
_UN_SRC = r"""
  const uint lane = thread_index_in_simdgroup;
  const uint hv = thread_position_in_grid.y;
  const uint r = thread_position_in_grid.z;   // token
  const uint o = (r * HV + hv) * DV + lane * 4;
  float a2 = 0.0f;
  for (int i = 0; i < 4; ++i) { float xi = yin[o + i]; a2 += xi * xi; }
  a2 = simd_sum(a2);
  const float red = metal::precise::rsqrt(a2 / DV + NORM_EPS);
  for (int i = 0; i < 4; ++i) {
    const bfloat16_t xn = nw[lane * 4 + i] * static_cast<bfloat16_t>(float(yin[o + i]) * red);
    const float zf = static_cast<float>(proj[r * PW + ZOFF + hv * DV + lane * 4 + i]);
    const float gate = GATE;
    out[o + i] = static_cast<bfloat16_t>(gate * static_cast<float>(xn));
  }
"""
_u_kernels = {}


def _f32(x):
    import numpy as np
    return repr(float(np.float32(x))) + "f"


def u_static(gdn):
    """Can stage U run on this GatedDeltaNet? (bf16, 128-wide heads, conv kernel 4, at most 32 value heads.)"""
    ok = getattr(gdn, "_u_ok", None)
    if ok is None:
        cw = gdn.conv1d.weight
        ok = gdn._u_ok = bool(
            gdn.dk == 128 and gdn.dv == 128 and gdn.n_v % gdn.n_k == 0 and gdn.n_v <= 32 and gdn.conv_kernel_size == 4
            and cw.dtype == mx.bfloat16 and tuple(cw.shape) == (gdn.conv_dim, 4, 1) and "bias" not in gdn.conv1d
            and gdn.norm.weight.dtype == mx.bfloat16 and gdn.norm.activation in ("sigmoid", "silu")
            and gdn.dt_bias.dtype == mx.bfloat16 and hasattr(gdn, "_fused_in"))
    return ok


def _u_kernels_for(gdn):
    key = (gdn.n_k, gdn.n_v, gdn.dk, gdn.dv, gdn.norm.activation, gdn.norm.eps)
    if key not in _u_kernels:
        import gdn_kernel_a
        Hk, Hv, Dk, Dv = key[:4]
        inv = Dk ** -0.5
        key_dim, val_dim = Hk * Dk, Hv * Dv
        conv = 2 * key_dim + val_dim
        defs = {"HK": Hk, "HV": Hv, "DK": Dk, "DV": Dv, "KEY": key_dim, "CONV": conv, "ZOFF": conv,
                "BOFF": conv + val_dim, "AOFF": conv + val_dim + Hv, "PW": conv + val_dim + 2 * Hv}
        hdr = gdn_kernel_a.HDR_OPS + "".join(f"constant constexpr int {n} = {v};\n" for n, v in defs.items())
        hdr += f"constant constexpr float QK_EPS = {_f32(1e-6 * inv ** 2)};\n"
        hdr += f"constant constexpr float NORM_EPS = {_f32(gdn.norm.eps)};\n"
        hdr += f"constant constexpr float Q_SCALE = {_f32(inv ** 2)};\nconstant constexpr float K_SCALE = {_f32(inv)};\n"
        gate = "SigmoidOp{}(zf)" if gdn.norm.activation == "sigmoid" else "zf * SigmoidOp{}(zf)"
        _u_kernels[key] = (
            mx.fast.metal_kernel(name=f"qwen4_gdn_prep_{Hk}_{Hv}", input_names=["proj", "cst", "cw", "A_log", "dt_bias", "bv", "av"],
                                 output_names=["q", "k", "v", "beta", "g"], source=_UP_SRC, header=hdr),
            mx.fast.metal_kernel(name=f"qwen4_gdn_norm_{Hk}_{Hv}_{gdn.norm.activation}",
                                 input_names=["yin", "proj", "nw"], output_names=["out"],
                                 source=_UN_SRC.replace("GATE", gate), header=hdr))
    return _u_kernels[key]


def u_prep(gdn, proj, cst, b, a):
    """proj [1, S, qkv | z | ..] bf16, cst [1, 3, conv_dim] bf16, b and a [1, S, Hv] bf16 (their own arrays: mlx
    sums these two small projections with another kernel than the fused weight, so they are not read from proj)
    -> q, k [1, S, Hk, 128], v [1, S, Hv, 128] and beta [1, S, Hv] in bf16, g [1, S, Hv] in float32: what
    GatedDeltaNet computes before the recurrence."""
    S, Hk, Hv = proj.shape[1], gdn.n_k, gdn.n_v
    kp, _ = _u_kernels_for(gdn)
    return kp(inputs=[proj, cst, gdn.conv1d.weight, gdn.A_log, gdn.dt_bias, b, a],
              grid=(32, 2 * Hk + Hv + 1, S), threadgroup=(32, 1, 1),
              output_shapes=[(1, S, Hk, gdn.dk), (1, S, Hk, gdn.dk), (1, S, Hv, gdn.dv), (1, S, Hv), (1, S, Hv)],
              output_dtypes=[proj.dtype, proj.dtype, proj.dtype, proj.dtype, mx.float32])


def u_norm(gdn, y, proj):
    """RMSNormGated of the recurrence output y [1, S, Hv, Dv] with the z gate inside proj -> [1, S, Hv * Dv]."""
    S, Hv = y.shape[1], gdn.n_v
    _, kn = _u_kernels_for(gdn)
    return kn(inputs=[y, proj, gdn.norm.weight], grid=(32, Hv, S), threadgroup=(32, 1, 1),
              output_shapes=[(1, S, Hv * gdn.dv)], output_dtypes=[y.dtype])[0]


def selftest_t(Hk, Hv, Dk, Dv, dtype=mx.bfloat16, tokens=(T_MIN_TOKENS, 150)):
    """Stage T against mlx-lm's recurrence kernel on random inputs of the model's shapes and dtypes, y and the new
    state bitwise. Each length is checked on data the kernel has not run on before: an output row that was never
    written would otherwise show an earlier run's correct values. Returns (ok, reason)."""
    from mlx_lm.kernels.gated_delta import gated_delta_kernel

    def data(T, seed):
        mx.random.seed(seed)
        q = (mx.random.normal((1, T, Hk, Dk)) * Dk ** -1.0).astype(dtype)
        k = (mx.random.normal((1, T, Hk, Dk)) * Dk ** -0.5).astype(dtype)
        v = mx.random.normal((1, T, Hv, Dv)).astype(dtype)
        g = mx.random.uniform(0.8, 1.0, (1, T, Hv))
        beta = mx.random.uniform(0.0, 1.0, (1, T, Hv)).astype(dtype)
        st = mx.random.normal((1, Hv, Dv, Dk)) * 0.1
        return q, k, v, g, beta, st

    try:
        for T in tokens:
            d = data(T, 1)
            if not t_ok(*d):
                return False, "shapes or dtypes not eligible"
            mx.eval(t_recur(*d))
            for seed in (2, 3):
                d = data(T, seed)
                a, b = t_recur(*d), gated_delta_kernel(*d, None)
                mx.eval(a, b)
                if not (bool(mx.array_equal(a[0].view(mx.uint16), b[0].view(mx.uint16)).item())
                        and bool(mx.array_equal(a[1].view(mx.uint32), b[1].view(mx.uint32)).item())):
                    return False, f"not bitwise equal to mlx-lm's gated delta kernel at {T} tokens"
                del a, b
    except Exception as e:  # noqa: BLE001
        return False, str(e).splitlines()[-1][:200]
    return True, None


# ------------------------------------------------------------------------------------------------ self-test


def selftest(model, stock_switch, q_sites=(), tol=2e-2):
    """Run each stage against the stock op on real weights. Stage Q: every distinct dense weight shape of q_sites
    ((w, scales, biases, group_size, bits) each) at its smallest eligible row count and at 2048 rows, bitwise.
    Stage Y: the first layer's experts, by tolerance. Returns {"Q": bool, "Y": bool} plus a reason for any that
    failed (for stage Y, a Metal build error if the installed mlx headers no longer fit)."""
    res = {}
    layers = model.layers
    mx.random.seed(20261205)
    try:
        ok, n = True, 0
        for w, sc, bi, gs, bits in q_sites:
            N, K = w.shape[0], w.shape[1] * 32 // bits
            for M in sorted({q_min_rows(N, K) or 2048, 2048}):
                x = mx.random.normal((1, M, K)).astype(mx.bfloat16)
                if not q_ok(x, w, sc, bi, gs, bits):
                    continue
                a = q_mm(x, w, sc, bi, gs, bits)
                b = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=bits)
                mx.eval(a, b)
                n += 1
                if not bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()):
                    ok = False
                    res["Q_reason"] = f"not bitwise equal to mx.quantized_matmul: weight {N} x {K}, {bits}-bit, {M} rows"
                    break
                del a, b, x
            if not ok:
                break
        if ok and not n:
            ok, res["Q_reason"] = False, "no eligible dense quantized weight found"
        res["Q"], res["Q_checked"] = ok, n
        mx.clear_cache()
    except Exception as e:  # noqa: BLE001
        res["Q"], res["Q_reason"] = False, str(e).splitlines()[-1][:200]
    try:
        sw = layers[0].mlp.switch_mlp
        E, P = sw.down_proj.weight.shape[0], layers[0].mlp.top_k
        x = mx.random.normal((1, 40, sw.down_proj.weight.shape[1])).astype(mx.bfloat16)
        idx = mx.argsort(mx.random.uniform(shape=(1, 40, E)), axis=-1)[..., :P].astype(mx.uint32)
        idx = mx.concatenate([idx[:, :30], mx.broadcast_to(idx[:, 30:31], (1, 10, P))], axis=1)  # one busy group
        ok = y_ok(sw, x, idx)
        if ok:
            a, b = y_call(sw, x, idx).astype(mx.float32), stock_switch(sw, x, idx).astype(mx.float32)
            mx.eval(a, b)
            rel = (mx.abs(a - b).mean() / mx.abs(b).mean()).item()
            ok = a.shape == b.shape and rel < tol
            res["Y_rel"] = rel
        res["Y"] = bool(ok)
        if not ok:
            res["Y_reason"] = "differs from the stock path by more than the tolerance, or shapes not eligible"
    except Exception as e:  # noqa: BLE001
        res["Y"], res["Y_reason"] = False, str(e).splitlines()[-1][:200]
    return res
