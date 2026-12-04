"""Kernel A (Gated DeltaNet conv + recurrence in one Metal kernel) and the bf16 op helpers its header needs.

Copied verbatim on 2026-12-04 from llm-research/experiments/inference-opt/kernels.py (_HDR_OPS, _GDN_SRC),
where it was written for Qwen3.5/3.6 and checked bit-exact against mlx_lm. qwen4_kernels.py stage A uses it.
"""

HDR_OPS = r"""
// Verbatim copies of mlx's Sigmoid (unary_ops.h) and LogAddExp (binary_ops.h) functors, so bf16/f32 results match
// mx.sigmoid / nn.silu / nn.softplus bit for bit (verified in test_kernels.py).
struct SigmoidOp {
  template <typename T> T operator()(T x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
struct LogAddExpOp {
  template <typename T> T operator()(T x, T y) thread {
    if (metal::isnan(x) || metal::isnan(y)) return metal::numeric_limits<T>::quiet_NaN();
    constexpr T inf = metal::numeric_limits<T>::infinity();
    T maxval = metal::max(x, y);
    T minval = metal::min(x, y);
    return (minval == -inf || maxval == inf) ? maxval : (maxval + log1p(metal::exp(minval - maxval)));
  }
};
"""

GDN_SRC = r"""
  threadgroup bfloat16_t q_s[DK];
  threadgroup bfloat16_t k_s[DK];
  threadgroup bfloat16_t v_s[DV];
  threadgroup bfloat16_t y_s[DV];
  threadgroup float red[4];

  const uint hv = threadgroup_position_in_grid.z;
  const uint hk = hv / (HV / HK);
  const uint tid = thread_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane_in_row = lane & 3;
  const uint dv_idx = thread_position_in_grid.y * 8 + lane / 4;

  // Issue the recurrent-state loads first: they are ~2/3 of this kernel's bytes.
  const device float* i_state = st + (size_t(hv) * DV + dv_idx) * DK + lane_in_row * VPL;
  float state[VPL];
  for (int i = 0; i < VPL; ++i) state[i] = i_state[i];

  // ---- depthwise conv over [conv_state; x] + silu, for the q/k channels of head hk and the v channels of head hv
  if (tid < 2 * DK + DV) {
    uint ch;
    if (tid < DK) ch = hk * DK + tid;
    else if (tid < 2 * DK) ch = KEY + hk * DK + (tid - DK);
    else ch = 2 * KEY + hv * DV + (tid - 2 * DK);
    const bfloat16_t s0 = cst[ch];
    const bfloat16_t s1 = cst[CONV + ch];
    const bfloat16_t s2 = cst[2 * CONV + ch];
    const bfloat16_t xv = proj[ch];
    float acc = 0.0f;
    acc += float(cw[ch * 4 + 0]) * float(s0);
    acc += float(cw[ch * 4 + 1]) * float(s1);
    acc += float(cw[ch * 4 + 2]) * float(s2);
    acc += float(cw[ch * 4 + CONV_TAP3]) * float(xv);
    const bfloat16_t c = static_cast<bfloat16_t>(acc);
    const bfloat16_t act = c * SigmoidOp{}(c);
    if (tid < DK) q_s[tid] = act;
    else if (tid < 2 * DK) k_s[tid - DK] = act;
    else v_s[tid - 2 * DK] = act;
    // new conv state = last 3 rows of [conv_state; x]; q/k channels are shared by Hv/Hk heads -> one writer
    if (tid >= 2 * DK || (hv % (HV / HK)) == 0) {
      cst_out[ch] = s1;
      cst_out[CONV + ch] = s2;
      cst_out[2 * CONV + ch] = xv;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- normalize_qk: rms_norm(q|k, eps * inv_scale^2) (mlx rms_single_row reduction), then bf16 scalar multiply
  if (sg < 2) {
    threadgroup bfloat16_t* src = (sg == 0) ? q_s : k_s;
    float a2 = 0.0f;
    for (int i = 0; i < 4; ++i) { float xi = src[lane * 4 + i]; a2 += xi * xi; }
    a2 = simd_sum(a2);
    if (lane == 0) red[sg] = metal::precise::rsqrt(a2 / DK + QK_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < DK) {
    const bfloat16_t t = static_cast<bfloat16_t>(float(q_s[tid]) * red[0]);
    q_s[tid] = static_cast<bfloat16_t>(Q_SCALE) * t;
  } else if (tid < 2 * DK) {
    const bfloat16_t t = static_cast<bfloat16_t>(float(k_s[tid - DK]) * red[1]);
    k_s[tid - DK] = static_cast<bfloat16_t>(K_SCALE) * t;
  }
  // ---- beta = sigmoid(b) (bf16); g = exp(-exp(f32(A_log)) * softplus(a + dt_bias)) (compute_g, f32 result)
  const bfloat16_t beta = SigmoidOp{}(proj[BOFF + hv]);
  const float ea = metal::precise::exp(static_cast<float>(A_log[hv]));
  const bfloat16_t apb = proj[AOFF + hv] + dt_bias[hv];
  const bfloat16_t sp = LogAddExpOp{}(apb, bfloat16_t(0));
  const float nea = -ea;
  const float gt = metal::precise::exp(nea * static_cast<float>(sp));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- gated delta recurrence, one step (verbatim gated_delta_step_packed_btree body, T = 1)
  {
    const threadgroup bfloat16_t* k_ = k_s + lane_in_row * VPL;
    const threadgroup bfloat16_t* q_ = q_s + lane_in_row * VPL;
    float part[PPL];
    for (int pb = 0; pb < PPL; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        int e = pb * 4 + i;
        state[e] = state[e] * gt;
        acc += state[e] * static_cast<float>(k_[e]);
      }
      part[pb] = acc;
    }
    float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
    kv_mem += simd_shuffle_xor(kv_mem, 1);
    kv_mem += simd_shuffle_xor(kv_mem, 2);
    const float delta = (static_cast<float>(v_s[dv_idx]) - kv_mem) * static_cast<float>(beta);
    for (int pb = 0; pb < PPL; ++pb) {
      float acc = 0.0f;
      for (int i = 0; i < 4; ++i) {
        int e = pb * 4 + i;
        state[e] = state[e] + static_cast<float>(k_[e]) * delta;
        acc += state[e] * static_cast<float>(q_[e]);
      }
      part[pb] = acc;
    }
    float out = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
    out += simd_shuffle_xor(out, 1);
    out += simd_shuffle_xor(out, 2);
    if (lane_in_row == 0) y_s[dv_idx] = static_cast<bfloat16_t>(out);
    device float* o_state = st_out + (size_t(hv) * DV + dv_idx) * DK + lane_in_row * VPL;
    for (int i = 0; i < VPL; ++i) o_state[i] = state[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- RMSNormGated: w * bf16(y * rsqrt(mean(y^2) + eps)), then bf16(silu_f32(z) * f32(that))
  if (sg == 0) {
    float a2 = 0.0f;
    for (int i = 0; i < 4; ++i) { float xi = y_s[lane * 4 + i]; a2 += xi * xi; }
    a2 = simd_sum(a2);
    if (lane == 0) red[2] = metal::precise::rsqrt(a2 / DV + NORM_EPS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < DV) {
    const bfloat16_t xn = nw[tid] * static_cast<bfloat16_t>(float(y_s[tid]) * red[2]);
    const float zf = static_cast<float>(proj[ZOFF + hv * DV + tid]);
    const float gate = zf * SigmoidOp{}(zf);
    y[hv * DV + tid] = static_cast<bfloat16_t>(GATE_EXPR);
  }
"""
