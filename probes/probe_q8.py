"""Which sum order does mx.quantized_matmul use for 8-bit weights at the shared expert's shapes?
Candidate orders: qmv_fast (8 values per lane, 256-value blocks) and qmv (4 values per lane, 128-value blocks)."""
import pathlib, sys
import mlx.core as mx
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import gdn_kernel_a

SRC = r"""
  const uint lane = thread_position_in_threadgroup.x;
  const uint rg = thread_position_in_grid.y;
  const uint r = thread_position_in_grid.z;
  float res[RS];
  for (int q = 0; q < RS; ++q) res[q] = 0.0f;
  for (int b = 0; b < I / (VPT * 32); ++b) {
    const uint off = b * VPT * 32 + lane * VPT;
    float xt[VPT]; float sum = 0.0f;
    for (int i = 0; i < VPT; ++i) { xt[i] = static_cast<float>(x[r * I + off + i]); sum += xt[i]; }
    const uint g = off / GS;
    for (int q = 0; q < RS; ++q) {
      const uint row = min(rg * RS + q, (uint)(O - 1));
      const device uint8_t* ws = (const device uint8_t*)w + row * I + off;
      float accum = 0.0f;
      for (int i = 0; i < VPT; ++i) accum += xt[i] * ws[i];
      res[q] += static_cast<float>(sc[row * (I / GS) + g]) * accum + sum * static_cast<float>(bi[row * (I / GS) + g]);
    }
  }
  for (int q = 0; q < RS; ++q) {
    const float s = simd_sum(res[q]);
    if (lane == 0 && rg * RS + q < O) out[r * O + rg * RS + q] = static_cast<bfloat16_t>(s);
  }
"""

def kern(O, I, GS, VPT, RS):
    hdr = gdn_kernel_a.HDR_OPS + "".join(f"constant constexpr int {k} = {v};\n" for k, v in
                                         dict(O=O, I=I, GS=GS, VPT=VPT, RS=RS).items())
    return mx.fast.metal_kernel(name=f"probe_{O}_{I}_{GS}_{VPT}_{RS}", input_names=["x", "w", "sc", "bi"],
                                output_names=["out"], source=SRC, header=hdr)

mx.random.seed(0)
for O, I, GS in ((1024, 2048, 128), (2048, 512, 128), (1, 2048, 64), (12320, 2048, 64), (2048, 4096, 64)):
    W = (mx.random.normal((O, I)) * 0.05).astype(mx.bfloat16)
    w, sc, bi = mx.quantize(W, group_size=GS, bits=8)
    for S in (1, 2, 3, 8, 16):
        x = (mx.random.normal((1, S, I)) * 2).astype(mx.bfloat16)
        ref = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=GS, bits=8)
        out = []
        for VPT in (8, 4):
            RS = 4
            (got,) = kern(O, I, GS, VPT, RS)(inputs=[x.reshape(-1), w, sc, bi], grid=(32, -(-O // RS), S),
                                             threadgroup=(32, 1, 1), output_shapes=[(1, S, O)], output_dtypes=[mx.bfloat16])
            bad = int((got.astype(mx.float32) != ref.astype(mx.float32)).sum().item())
            out.append(f"vpt{VPT}: {bad}/{ref.size} differ")
        print(f"O={O} I={I} gs={GS} S={S}  scales {sc.dtype}  " + "   ".join(out), flush=True)
