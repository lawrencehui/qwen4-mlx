"""How far are MLX's expert matmuls from what this GPU can do on the same bytes?

python matmul_ceiling.py MODEL_DIR [variant ...]

Real weights, all 40 layers in ONE mx.eval with no dependency between layers (as matmul_floor.py), 8 experts per
layer (a different fixed set per layer), one token. Only the mx.eval is timed (the graph is built before the
clock starts); median of 30 after 10 warm-ups. For the experts' fused gate|up matmul (4-bit, group 64,
8 x 1024 x 2048 values, 9.4 MB per layer) and their down matmul (8 x 2048 x 512 values, 4.7 MB per layer):

  mlx     mx.gather_qmm, as the port calls it
  launch  a kernel on the same grid that reads nothing and writes the same output (launch + output cost)
  read    a kernel that reads exactly the weight words mlx's qmv reads, in the same thread layout, and only adds
          them as integers: what the memory system delivers for this access pattern
  qmv     the same sums as mlx's qmv_fast, written here (checked bitwise against mlx)
  qmvg    one quantization group per lane (64 contiguous values), scale and bias applied once per row
Writes results/matmul_ceiling.json.
"""
import json, pathlib, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_tok  # noqa: E402

RPS = 4  # output rows per simdgroup

HDR = """
constant constexpr int O = {O};      // output rows per expert
constant constexpr int D = {D};      // input size
constant constexpr int WPR = {WPR};  // uint32 words per weight row
constant constexpr int G = {G};      // quantization groups per row
constant constexpr int NB = {NB};    // 512-value blocks per row
constant constexpr int RPS = {RPS};
"""

LAUNCH_SRC = r"""
  const uint lane = thread_position_in_threadgroup.x;
  const uint rg = thread_position_in_grid.y;
  const uint k = thread_position_in_grid.z;
  if (lane == 0) for (int r = 0; r < RPS; ++r) out[k * O + rg * RPS + r] = static_cast<bfloat16_t>(0.0f);
"""

READ_SRC = r"""
  const uint lane = thread_position_in_threadgroup.x;
  const uint rg = thread_position_in_grid.y;
  const uint k = thread_position_in_grid.z;
  const uint e = idx[k];
  const uint base = (e * O + rg * RPS) * WPR + lane * 2;
  uint acc[RPS];
  for (int r = 0; r < RPS; ++r) acc[r] = 0;
  for (int b = 0; b < NB; ++b) {
    for (int r = 0; r < RPS; ++r) {
      const uint o = base + r * WPR + b * 64;
      acc[r] += w[o] + w[o + 1];
    }
  }
  for (int r = 0; r < RPS; ++r) {
    const uint s = simd_sum(acc[r]);
    if (lane == 0) out[k * O + rg * RPS + r] = s;
  }
"""

# mlx's qmv_fast_impl for 4 bits: 16 values per lane per 512-value block, x pre-divided so the nibble masks need
# no shift, scale * accum + sum * bias per (row, block), simd_sum over the 32 lanes.
QMV_SRC = r"""
  const uint lane = thread_position_in_threadgroup.x;
  const uint rg = thread_position_in_grid.y;
  const uint k = thread_position_in_grid.z;
  const uint e = idx[k];
  const uint row0 = e * O + rg * RPS;
  float res[RPS];
  for (int r = 0; r < RPS; ++r) res[r] = 0.0f;
  for (int b = 0; b < NB; ++b) {
    float xt[16];
    float sum = 0.0f;
    const uint xo = XROW + b * 512 + lane * 16;
    for (int i = 0; i < 16; i += 4) {
      const float x0 = static_cast<float>(x[xo + i]), x1 = static_cast<float>(x[xo + i + 1]),
                  x2 = static_cast<float>(x[xo + i + 2]), x3 = static_cast<float>(x[xo + i + 3]);
      sum += x0 + x1 + x2 + x3;
      xt[i] = x0; xt[i + 1] = x1 / 16.0f; xt[i + 2] = x2 / 256.0f; xt[i + 3] = x3 / 4096.0f;
    }
    const uint g = (b * 512 + lane * 16) / (D / G);
    for (int r = 0; r < RPS; ++r) {
      const device uint16_t* ws = (const device uint16_t*)(w + (row0 + r) * WPR + b * 64 + lane * 2);
      float accum = 0.0f;
      for (int i = 0; i < 4; i++) {
        accum += (xt[4 * i] * (ws[i] & 0x000f) + xt[4 * i + 1] * (ws[i] & 0x00f0) +
                  xt[4 * i + 2] * (ws[i] & 0x0f00) + xt[4 * i + 3] * (ws[i] & 0xf000));
      }
      const float s = static_cast<float>(sc[(row0 + r) * G + g]);
      const float bb = static_cast<float>(bi[(row0 + r) * G + g]);
      res[r] += s * accum + sum * bb;
    }
  }
  for (int r = 0; r < RPS; ++r) {
    const float s = simd_sum(res[r]);
    if (lane == 0) out[k * O + rg * RPS + r] = static_cast<bfloat16_t>(s);
  }
"""

# One quantization group (64 contiguous values, 8 words) per lane and pass; lanes stride over the row's groups.
QMVG_SRC = r"""
  const uint lane = thread_position_in_threadgroup.x;
  const uint rg = thread_position_in_grid.y;
  const uint k = thread_position_in_grid.z;
  const uint e = idx[k];
  const uint row0 = e * O + rg * RPS;
  float res[RPS];
  for (int r = 0; r < RPS; ++r) res[r] = 0.0f;
  for (uint g = lane; g < G; g += 32) {
    float acc[RPS];
    for (int r = 0; r < RPS; ++r) acc[r] = 0.0f;
    float sum = 0.0f;
    for (int c = 0; c < 4; ++c) {       // 16 values = 2 words at a time
      float xt[16];
      const uint xo = XROW + g * 64 + c * 16;
      for (int i = 0; i < 16; i += 4) {
        const float x0 = static_cast<float>(x[xo + i]), x1 = static_cast<float>(x[xo + i + 1]),
                  x2 = static_cast<float>(x[xo + i + 2]), x3 = static_cast<float>(x[xo + i + 3]);
        sum += x0 + x1 + x2 + x3;
        xt[i] = x0; xt[i + 1] = x1 / 16.0f; xt[i + 2] = x2 / 256.0f; xt[i + 3] = x3 / 4096.0f;
      }
      for (int r = 0; r < RPS; ++r) {
        const device uint16_t* ws = (const device uint16_t*)(w + (row0 + r) * WPR + g * 8 + c * 2);
        float a = 0.0f;
        for (int i = 0; i < 4; i++) {
          a += (xt[4 * i] * (ws[i] & 0x000f) + xt[4 * i + 1] * (ws[i] & 0x00f0) +
                xt[4 * i + 2] * (ws[i] & 0x0f00) + xt[4 * i + 3] * (ws[i] & 0xf000));
        }
        acc[r] += a;
      }
    }
    for (int r = 0; r < RPS; ++r)
      res[r] += static_cast<float>(sc[(row0 + r) * G + g]) * acc[r] + sum * static_cast<float>(bi[(row0 + r) * G + g]);
  }
  for (int r = 0; r < RPS; ++r) {
    const float s = simd_sum(res[r]);
    if (lane == 0) out[k * O + rg * RPS + r] = static_cast<bfloat16_t>(s);
  }
"""

_kern = {}


def kern(name, src, O, D, xrow):
    key = (name, O, D, xrow)
    if key not in _kern:
        hdr = HDR.format(O=O, D=D, WPR=D // 8, G=D // 64, NB=D // 512, RPS=RPS)
        hdr += f"#define XROW {'(k * D)' if xrow else '0'}\n"
        ins = {"launch": ["idx"], "read": ["w", "idx"]}.get(name, ["x", "w", "sc", "bi", "idx"])
        _kern[key] = (mx.fast.metal_kernel(name=f"ceil_{name}_{O}_{D}_{int(xrow)}", input_names=ins,
                                           output_names=["out"], source=src, header=hdr), ins)
    return _kern[key]


def call(name, src, x, w, sc, bi, idx, xrow):
    """x [D] (or [8, D] when xrow), w [E, O, D/8] uint32, sc/bi [E, O, D/64], idx [8] -> out [8, O]."""
    O, D = w.shape[1], w.shape[2] * 8
    k, ins = kern(name, src, O, D, xrow)
    args = {"x": x, "w": w, "sc": sc, "bi": bi, "idx": idx}
    odt = mx.uint32 if name == "read" else mx.bfloat16
    return k(inputs=[args[n] for n in ins], grid=(32, O // RPS, 8), threadgroup=(32, 1, 1),
             output_shapes=[(8, O)], output_dtypes=[odt])[0]


def med(build, n=30, warm=10):
    ts = []
    for _ in range(n + warm):
        arrs = build()
        t = time.perf_counter()
        mx.eval(arrs)
        ts.append(time.perf_counter() - t)
    return statistics.median(ts[warm:]) * 1e3


def main():
    model, _ = qwen4_tok.load(sys.argv[1])
    want = sys.argv[2:] or ["mlx", "launch", "read", "qmv", "qmvg"]
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True), flush=True)
    mx.random.seed(0)
    x = mx.random.normal((1, 1, 2048)).astype(mx.bfloat16)
    act = mx.random.normal((1, 1, 8, 1, 512)).astype(mx.bfloat16)
    layers = []
    for i, l in enumerate(model.model.layers):
        sw = l.mlp.switch_mlp
        idx = ((mx.arange(8, dtype=mx.uint32) * 31 + 7 * i) % 256).reshape(1, 1, 8)
        layers.append((sw._fused_gu, sw.down_proj, idx))
    mx.eval(x, act, [t[2] for t in layers])
    f0, d0, _ = layers[0]
    print("gate|up", f0["w"].shape, f0["w"].dtype, f0["s"].shape, f0["s"].dtype, "| down", d0.weight.shape,
          d0.scales.shape, flush=True)
    lhs1, lhs2 = K._lhs_consts((1, 1, 8))
    x5 = mx.expand_dims(x, (-2, -3))
    gu_mb = 40 * 8 * (f0["w"][0].nbytes + f0["s"][0].nbytes + f0["b"][0].nbytes) / 1e6
    dn_mb = 40 * 8 * (d0.weight[0].nbytes + d0.scales[0].nbytes + d0.biases[0].nbytes) / 1e6

    def gu(name):
        if name == "mlx":
            return [mx.gather_qmm(x5, f["w"], f["s"], f["b"], lhs_indices=lhs1, rhs_indices=i, transpose=True,
                                  group_size=f["gs"], bits=f["bits"], mode=f["mode"], sorted_indices=False)
                    for f, _, i in layers]
        src = {"launch": LAUNCH_SRC, "read": READ_SRC, "qmv": QMV_SRC, "qmvg": QMVG_SRC}[name]
        return [call(name, src, x.reshape(-1), f["w"], f["s"], f["b"], i.reshape(-1), False) for f, _, i in layers]

    def dn(name):
        if name == "mlx":
            return [mx.gather_qmm(act, d.weight, d.scales, d.biases, lhs_indices=lhs2, rhs_indices=i,
                                  transpose=True, group_size=d.group_size, bits=d.bits, mode=d.mode,
                                  sorted_indices=False) for _, d, i in layers]
        src = {"launch": LAUNCH_SRC, "read": READ_SRC, "qmv": QMV_SRC, "qmvg": QMVG_SRC}[name]
        return [call(name, src, act.reshape(8, 512), d.weight, d.scales, d.biases, i.reshape(-1), True)
                for _, d, i in layers]

    # Same numbers as mlx? (first layer)
    ref_gu, ref_dn = gu("mlx")[0].reshape(8, -1), dn("mlx")[0].reshape(8, -1)
    for name in want:
        if name in ("qmv", "qmvg"):
            for tag, ref, got in (("gate|up", ref_gu, gu(name)[0]), ("down", ref_dn, dn(name)[0])):
                a, b = ref.astype(mx.float32), got.astype(mx.float32)
                diff = mx.abs(a - b)
                print(f"check {name} {tag}: {int((diff > 0).sum().item())} of {a.size} differ from mlx, "
                      f"max |diff| {float(diff.max().item()):.3g} (scale {float(mx.abs(a).max().item()):.3g})", flush=True)

    out = {"gate_up_MB": gu_mb, "down_MB": dn_mb, "ms": {}}
    for rnd in range(2):  # two interleaved rounds, to see drift
        for name in want:
            a, b = med(lambda: gu(name)), med(lambda: dn(name))
            out["ms"].setdefault(name, []).append([a, b])
            print(f"round {rnd} {name:7s} gate|up {a:6.3f} ms ({gu_mb / a:5.0f} GB/s)   down {b:6.3f} ms "
                  f"({dn_mb / b:5.0f} GB/s)", flush=True)
    (HERE / "results" / "matmul_ceiling.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
