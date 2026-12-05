"""Kernels that were built, measured and not kept, for the probes (qmm_lab.py, expert_lab.py).

  mlx_header()  everything in mlx's quantized.h before its first kernel entry point, as a custom-kernel header
  qmm_t()       mlx's own batched quantized matmul (qmm_t_impl) on other tile sizes. Bitwise equal to stock when
                stock does not split its sum over K (it does for small outputs), 7 to 11% faster on 64 x 64 tiles.
                Not kept: dequantize + mlx's float matmul is bitwise equal too and 30 to 36% faster.
  dmm()         a dense direct-load matmul in stage Y's lane layout. Not kept: 4-bit weights 15% faster than
                stock and not bitwise; 8-bit weights slower than stock at every tile that fits (2 x 2: 0.95x;
                8 accumulator fragments a lane: 0.5x, the register cliff).
Numbers: results/qmm_lab_*.log, M1 Max, 2026-12-05.
"""
import pathlib, re, sys

import mlx.core as mx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from qwen4_prefill import _txt, steel_header  # noqa: E402

_hdr = {}
_kern = {}


def mlx_header(align_N=True, align_K=True):
    """steel_header() plus the quantized loaders and impls: everything in quantized.h before its first kernel entry
    point. Its three function constants become constants, and the impls take plain ints."""
    key = ("quantized", align_N, align_K)
    if key not in _hdr:
        q = _txt("quantized.h")
        q = q[: q.index("[[kernel]]")]
        q = q[: q.rindex("template <")]
        for n, v in (("align_M", True), ("align_N", align_N), ("align_K", align_K)):
            q, c = re.subn(rf"constant bool {n} \[\[function_constant\(\d+\)\]\];",
                           f"static constant constexpr const bool {n} = {'true' if v else 'false'};", q)
            assert c == 1, n
        q = re.sub(r"const constant int& (\w+)([,)])", r"const int \1\2", q)
        _hdr[key] = steel_header() + "\n" + _txt("quantized_utils.h") + "\n" + q
    return _hdr[key]


QBM, QBN, QBK = 64, 64, 32  # output tile and input columns per step (mlx: 32, 32, 32)
Q_MIN_ROWS = 64


def qmm_ok(x, w, sc, bi, gs, bits):
    return (x.ndim == 3 and x.shape[0] == 1 and x.shape[1] >= Q_MIN_ROWS and x.dtype == mx.bfloat16
            and w.ndim == 2 and bi is not None and sc.dtype == mx.bfloat16 and bi.dtype == mx.bfloat16
            and bits in (4, 8) and gs % QBK == 0 and x.shape[2] % QBK == 0 and w.dtype == mx.uint32)


def qmm_t(x, w, sc, bi, gs, bits, BM=None, BN=None, BK=None):
    """x [1, M, K] bf16 @ dequantized(w [N, K])^T -> [1, M, N]: mlx's qmm_t_impl on BM x BN tiles. Bitwise equal to
    mx.quantized_matmul (same 8-wide block multiply over the same columns in the same order)."""
    BM, BN, BK = BM or QBM, BN or QBN, BK or QBK
    _, M, K = x.shape
    N = w.shape[0]
    key = ("q", N, K, gs, bits, BM, BN, BK)
    if key not in _kern:
        src = f"""
  threadgroup bfloat16_t Xs[{BM} * ({BK} + 8)];
  threadgroup bfloat16_t Ws[{BN} * ({BK} + 8)];
  qmm_t_impl<bfloat16_t, {gs}, {bits}, {'true' if N % BN == 0 else 'false'}, bfloat16_t, {BM}, {BK}, {BN}>(
      (const device uint32_t*)w, sc, bi, x, out, Xs, Ws, {K}, {N}, x_shape[1], {K},
      threadgroup_position_in_grid, thread_index_in_threadgroup, simdgroup_index_in_threadgroup,
      thread_index_in_simdgroup);
"""
        _kern[key] = mx.fast.metal_kernel(name=f"qwen4_qmm_t_{N}_{K}_{gs}_{bits}_{BM}_{BN}_{BK}",
                                          input_names=["x", "w", "sc", "bi"], output_names=["out"], source=src,
                                          header=mlx_header())
    (out,) = _kern[key](inputs=[x, w, sc, bi], grid=(32 * -(-N // BN), 2 * -(-M // BM), 2), threadgroup=(32, 2, 2),
                        output_shapes=[(1, M, N)], output_dtypes=[x.dtype])
    return out


# dmm: one simdgroup computes 8 TM rows x 8 TN weight rows, reading the packed weights
# straight into the 8 x 8 block multiply (no threadgroup tile, no barrier), in the lane layout of stage Y below:
# lane (fm, fn) reads 32 packed weights of row fm at columns 16 fn .. 16 fn + 31 of each 128-column block and 16
# inputs of rows fn, fn + 1 at columns 16 fm .. 16 fm + 15. Not bitwise equal to mx.quantized_matmul for the two
# reasons given in the module docstring (weights not rounded to bf16, strided column order).
_L_SRC = r"""
  using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;
  using frag_t = Frag::frag_type;
  const int M = x_shape[1];
  const int row = threadgroup_position_in_grid.y * (8 * TM);
  const int col = threadgroup_position_in_grid.x * (8 * TN);
  const short2 coord = Frag::get_coord(thread_index_in_simdgroup);
  const short fn = coord.x;
  const short fm = coord.y;
  const int row_words = K * BITS / 32;
  const int row_scales = K / GS;
  const int64_t wrow = col + fm;
  const device uint* wl = (const device uint*)w + wrow * row_words + 16 * fn * BITS / 32;
  const device bfloat16_t* scp = sc + wrow * row_scales + 16 * fn / GS;
  const device bfloat16_t* bip = bi + wrow * row_scales + 16 * fn / GS;
  const device bfloat16_t* xp = x + int64_t(row + fn) * K + 16 * fm;
  bool live[TM][2];
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) live[mt][j] = row + 8 * mt + fn + j < M;
  }
  frag_t C[TN][TM];
  STEEL_PRAGMA_UNROLL
  for (short t = 0; t < TN; t++) {
    STEEL_PRAGMA_UNROLL
    for (short mt = 0; mt < TM; mt++) C[t][mt] = frag_t(0);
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
          xs[mt][j][h] = live[mt][j] ? *(const device vec<bfloat16_t, 8>*)(xr + 8 * h) : vec<bfloat16_t, 8>(0);
        }
      }
    }
    float scl[TN];
    float bsl[TN];
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      const int64_t si = 8 * t * int64_t(row_scales) + k / GS;
      scl[t] = float(scp[si]);
      bsl[t] = float(bip[si]);
    }
    const int kw = k * BITS / 32;
#if PRELOAD
    uint ws[TN][2 * WPH];
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 2 * WPH; i++) ws[t][i] = wl[8 * t * int64_t(row_words) + kw + i];
    }
#endif
    // The lane's 32 weights are two runs of 16: WPH words each. Word cp of both runs holds 2 chunks of 16 bits,
    // and a chunk holds SPC = 16 / BITS weights: the sub-steps f = SPC (2 cp + hf) + i of the 16 block multiplies.
    STEEL_PRAGMA_UNROLL
    for (short cp = 0; cp < WPH; cp++) {
      uint lo[TN];
      uint hi[TN];
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t++) {
#if PRELOAD
        lo[t] = ws[t][cp];
        hi[t] = ws[t][WPH + cp];
#else
        lo[t] = wl[8 * t * int64_t(row_words) + kw + cp];
        hi[t] = wl[8 * t * int64_t(row_words) + kw + WPH + cp];
#endif
      }
      STEEL_PRAGMA_UNROLL
      for (short hf = 0; hf < 2; hf++) {
        frag_t b[SPC][TM];
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < SPC; i++) {
          const short f = SPC * (2 * cp + hf) + i;
          STEEL_PRAGMA_UNROLL
          for (short mt = 0; mt < TM; mt++) {
            b[i][mt] = frag_t(float(xs[mt][0][f / 8][f % 8]), float(xs[mt][1][f / 8][f % 8]));
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; t++) {
          const uint q = hf == 0 ? (lo[t] & 0xffff) | (hi[t] << 16) : (lo[t] >> 16) | (hi[t] & 0xffff0000);
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < SPC; i++) {
            // With 0x6400 set each half reads as the half float 1024 + code, and taking 1024 off again is exact.
            const half2 v = as_type<half2>(((q >> (BITS * i)) & QMASK) | 0x64006400) - half2(1024.0h);
            frag_t a(fma(float(v.x), scl[t], bsl[t]), fma(float(v.y), scl[t], bsl[t]));
            STEEL_PRAGMA_UNROLL
            for (short mt = 0; mt < TM; mt++) Frag::mma(C[t][mt], a, b[i][mt], C[t][mt]);
          }
        }
      }
    }
  }
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) {
      if (live[mt][j]) {
        device bfloat16_t* yr = out + int64_t(row + 8 * mt + fn + j) * N + col + fm;
        STEEL_PRAGMA_UNROLL
        for (short t = 0; t < TN; t++) yr[8 * t] = static_cast<bfloat16_t>(C[t][mt][j]);
      }
    }
  }
"""
L_TM, L_TN = 2, 4
L_MIN_ROWS = 64


def dmm_ok(x, w, sc, bi, gs, bits, TN=None):
    return (x.ndim == 3 and x.shape[0] == 1 and x.shape[1] >= L_MIN_ROWS and x.dtype == mx.bfloat16
            and w.ndim == 2 and bi is not None and sc.dtype == mx.bfloat16 and bi.dtype == mx.bfloat16
            and bits in (4, 8) and gs in (32, 64, 128) and x.shape[2] % 128 == 0 and w.dtype == mx.uint32
            and w.shape[0] % (8 * (TN or L_TN)) == 0)


def dmm(x, w, sc, bi, gs, bits, TM=None, TN=None, preload=False):
    """x [1, M, K] bf16 @ dequantized(w [N, K])^T -> [1, M, N], the direct-load block multiply."""
    TM, TN = TM or L_TM, TN or L_TN
    _, M, K = x.shape
    N = w.shape[0]
    key = ("l", N, K, gs, bits, TM, TN, preload)
    if key not in _kern:
        hdr = steel_header() + f"""
constant constexpr int TM = {TM};
constant constexpr int TN = {TN};
constant constexpr int K = {K};
constant constexpr int N = {N};
constant constexpr int GS = {gs};
constant constexpr int BITS = {bits};
constant constexpr int WPH = {bits // 2};      // words in a run of 16 weights
constant constexpr int SPC = {16 // bits};     // weights in a 16-bit chunk
constant constexpr uint QMASK = {'0x000f000f' if bits == 4 else '0x00ff00ff'};
#define PRELOAD {1 if preload else 0}
"""
        _kern[key] = mx.fast.metal_kernel(
            name=f"qwen4_dmm_{N}_{K}_{gs}_{bits}_{TM}_{TN}_{int(preload)}", input_names=["x", "w", "sc", "bi"],
            output_names=["out"], source=_L_SRC, header=hdr)
    (out,) = _kern[key](inputs=[x, w, sc, bi], grid=(32 * (N // (8 * TN)), -(-M // (8 * TM)), 1),
                        threadgroup=(32, 1, 1), output_shapes=[(1, M, N)], output_dtypes=[x.dtype])
    return out
