"""MLX port of the alesha-pro/Strata `qwen4-opt` decode ideas, for mlx_lm's qwen4_exp (Qwen4-35B-A3B).

The CUDA fork (README, 2026-12-04) does three things for batch-1 decode on an RTX 3090:
  1. a fused 256x8 router (+ resident expert planner) in one kernel launch,
  2. sm_86 kernel fusion and defaults (fused quantized GEMVs, in-place q8, fused GDN / bf16 GEMV paths),
  3. a native MTP draft head packed with Q4_0 experts and a 40.5K English draft vocabulary.
The planner is moot here (all experts are resident in unified memory). This module ports 1 and 2:

  stage F (exact): one quantized matmul where several read the same input, on the same packed bytes
    GatedDeltaNet  in_proj_qkv | in_proj_z | in_proj_b | in_proj_a          4 -> 1   (30 layers, 8-bit g64)
    Attention      q_proj | k_proj | v_proj | indexer.index_qk_proj          4 -> 1   (10 layers, 8-bit g64)
    shared expert  gate_proj | up_proj                                       2 -> 1   (40 layers, 8-bit g128)
    experts        switch gate_proj | up_proj (gather_qmm)                   2 -> 1   (40 layers, 4-bit g64)
  stage R (router, ~ the fork's route kernel): one Metal kernel takes the router logits and does
    top-8 of 256 (argpartition semantics) + softmax over the 8 picked logits, in float32.
  stage C (compile): mx.compile of the elementwise chains around the matmuls
    (GatedResidual mix, inject, RMSNorms, MoE combine), so MLX fuses them into fewer kernels.

Later stages, all decode-only (batch 1, one token, or up to VMAX tokens in MTP verify mode, FLAGS["V"]):
  stage A (exact)  Gated DeltaNet conv + recurrence in one kernel (gdn_kernel_a.py)
  stage B (exact)  MoE combine + the MLP-side inject in one kernel
  stage G (exact)  GatedResidual after its up matmul in one kernel
  stage I (exact)  constant gather_qmm lhs indices
  stage M (float)  the whole GatedResidual in two kernels on the packed 8-bit weights
  stage P (exact)  the PLE's n-gram hash + 16 table lookups in two kernels; one PLE call for S verify tokens
  stage E (float)  router logits from one wide kernel on the bf16 weight (no float32 casts, no matmul)
"exact" = bitwise equal to stock on the tiny-model tests; "float" = float sums in another order than mlx's
kernels, checked by tolerance on the tiny model and by KL on the real weights (see README).

patch(model, F=True, R=True, C=True, ...) -> dict of what was applied. The patch is one-way (reload the model to
compare variants), but FLAGS["M" | "P" | "E" | "V"] can be switched at run time.
"""
import math

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers import moe as MOE
from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
from mlx_lm.models.qwen4_exp import layers as L

# ------------------------------------------------------------------------------------------------ stage F helpers


def _cat(mods, axis):
    m0 = mods[0]
    for m in mods:
        assert isinstance(m, (nn.QuantizedLinear, MOE.QuantizedSwitchLinear)), type(m)
        assert (m.group_size, m.bits, m.mode) == (m0.group_size, m0.bits, m0.mode), [
            (x.group_size, x.bits, x.mode) for x in mods]
        assert "bias" not in m, "biased projections not handled"
    w = mx.concatenate([m.weight for m in mods], axis)
    s = mx.concatenate([m.scales for m in mods], axis)
    b = mx.concatenate([m.biases for m in mods], axis) if m0.get("biases") is not None else None
    sizes = [m.weight.shape[axis] for m in mods]
    offs = [sum(sizes[: i + 1]) for i in range(len(sizes) - 1)]
    mx.eval(w, s, *([b] if b is not None else []))
    for m in mods:  # the fused copy replaces them
        m.weight = mx.zeros((0,), dtype=m.weight.dtype)
        m.scales = mx.zeros((0,), dtype=m.scales.dtype)
        if m.get("biases") is not None:
            m.biases = mx.zeros((0,), dtype=m.biases.dtype)
    return {"w": w, "s": s, "b": b, "gs": m0.group_size, "bits": m0.bits, "mode": m0.mode, "offs": offs}


def _qmm(x, f):
    return mx.quantized_matmul(x, f["w"], f["s"], f["b"], transpose=True, group_size=f["gs"], bits=f["bits"],
                               mode=f["mode"])


# ------------------------------------------------------------------------------------------------ GatedDeltaNet


def _gdn_call(self, x, mask=None, cache=None):
    B, S, _ = x.shape
    if hasattr(self, "_fused_in"):
        mixed_qkv, z, b, a = mx.split(_qmm(x, self._fused_in), self._fused_in["offs"], axis=-1)
    else:
        mixed_qkv, z, b, a = self.in_proj_qkv(x), self.in_proj_z(x), self.in_proj_b(x), self.in_proj_a(x)
    z = z.reshape(B, S, self.n_v, self.dv)
    conv_state = (cache[0] if (cache is not None and cache[0] is not None)
                  else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype))
    if mask is not None:
        mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    if cache is not None:
        cache[0] = L._keep_last(conv_input, n=self.conv_kernel_size - 1, lengths=cache.lengths)
    conv_out = nn.silu(self.conv1d(conv_input))
    q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
    q = q.reshape(B, S, self.n_k, self.dk)
    k = k.reshape(B, S, self.n_k, self.dk)
    v = v.reshape(B, S, self.n_v, self.dv)
    q, k = normalize_qk(q, k, inv_scale=self.dk ** -0.5, eps=1e-6)
    state = cache[1] if cache is not None else None
    out, state = gated_delta_update(q, k, v, a=a, b=b, A_log=self.A_log, dt_bias=self.dt_bias, state=state,
                                    mask=mask, use_kernel=not self.training)
    if cache is not None:
        cache[1] = state
        cache.advance(S)
    return self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))


# ------------------------------------------------------------------------------------------------ Attention


class _Stash(nn.Module):
    """Stands in for indexer.index_qk_proj: returns the slice the fused matmul already computed."""

    def __init__(self):
        super().__init__()
        self._val = None

    def __call__(self, x):
        v, self._val = self._val, None
        assert v is not None, "fused attention path did not stash the indexer projection"
        return v


_orig_attn_call = L.Attention.__call__


def _attn_call(self, x, mask=None, cache=None):
    if not hasattr(self, "_fused_qkvi"):
        return _orig_attn_call(self, x, mask, cache)
    q_all, k_all, v_all, qk_idx = mx.split(_qmm(x, self._fused_qkvi), self._fused_qkvi["offs"], axis=-1)
    self.indexer.index_qk_proj._val = qk_idx
    self._pre = (q_all, k_all, v_all)
    return _orig_attn_call(self, x, mask, cache)


class _Pre(nn.Module):
    """Stands in for q_proj / k_proj / v_proj: returns the slice from the fused matmul."""

    def __init__(self, owner_slot):
        super().__init__()
        self.slot = owner_slot
        self._owner = None

    def __call__(self, x):
        return self._owner()._pre[self.slot]


# ------------------------------------------------------------------------------------------------ MoE

_ROUTE_SRC = r"""
  // One threadgroup per token; E threads, thread t owns expert t. Top-K by rank: expert t is picked when fewer than
  // K experts beat it (larger logit, or equal logit and lower index: argpartition's stable order on -logits).
  const uint tid = thread_position_in_threadgroup.x;
  const uint row = threadgroup_position_in_grid.x;
  const float v = static_cast<float>(logits[row * E + tid]);
  threadgroup float vals[E];
  vals[tid] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int rank = 0;
  for (int j = 0; j < E; ++j) {
    const float u = vals[j];
    rank += (u > v || (u == v && j < (int)tid)) ? 1 : 0;
  }
  threadgroup float sel[K];
  threadgroup uint selid[K];
  if (rank < K) { sel[rank] = v; selid[rank] = tid; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float m = sel[0];
    for (int j = 1; j < K; ++j) m = metal::max(m, sel[j]);
    float e[K]; float s = 0.0f;
    for (int j = 0; j < K; ++j) { e[j] = metal::exp(sel[j] - m); s += e[j]; }
    for (int j = 0; j < K; ++j) { inds[row * K + j] = selid[j]; w[row * K + j] = e[j] / s; }
  }
"""
_route_kernels = {}


def moe_route(logits, K):
    """logits [..., E] float32 -> (inds [..., K] uint32, w [..., K] float32), w = softmax over the K picked logits.
    The order of the K picks is by rank (descending logit), which the weighted sum does not depend on."""
    E = logits.shape[-1]
    key = (E, K)
    if key not in _route_kernels:
        assert E <= 1024
        _route_kernels[key] = mx.fast.metal_kernel(
            name=f"qwen4_route_{E}x{K}", input_names=["logits"], output_names=["inds", "w"], source=_ROUTE_SRC,
            header=f"constant constexpr int E = {E};\nconstant constexpr int K = {K};\n")
    lead = logits.shape[:-1]
    n = 1
    for d in lead:
        n *= d
    inds, w = _route_kernels[key](inputs=[logits.reshape(n, E)], grid=(n * E, 1, 1), threadgroup=(E, 1, 1),
                                  output_shapes=[(n, K), (n, K)], output_dtypes=[mx.uint32, mx.float32])
    return inds.reshape(*lead, K), w.reshape(*lead, K)


# Stage E: the router logits from one wide kernel. Stock casts x and the 256 x 2048 router weight to float32 every
# step (two AsType kernels, one of them writes 2 MB) and then runs the matmul: 3 kernels before the route kernel.
# Here one simdgroup (32 threads) per expert reads x and the weight as stored and sums in float32.
# The sum order is not mlx's matmul order, so logits differ in the last float32 bits: checked by tolerance and KL.
# Measured 2026-12-04 on real decode (512-token context): +3.6%. Two other designs lost and are not kept:
# one kernel that also does the top-K (one thread per expert, a 2048-long loop each) was 10% slower than stock,
# and adding the shared expert's gate logit to that kernel cost another 9%. A kernel in the dependency chain
# costs its slowest thread, so many threads with short loops win over few threads with long ones.
_LOGITS_SRC = r"""
  const uint lane = thread_position_in_threadgroup.x;
  const uint e = thread_position_in_grid.y;
  const uint row = thread_position_in_grid.z;
  const uint xo = row * D + lane * LW;
  const uint wo = e * D + lane * LW;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int i = 0; i < LW; i += 4) {
    a0 += static_cast<float>(x[xo + i]) * static_cast<float>(wr[wo + i]);
    a1 += static_cast<float>(x[xo + i + 1]) * static_cast<float>(wr[wo + i + 1]);
    a2 += static_cast<float>(x[xo + i + 2]) * static_cast<float>(wr[wo + i + 2]);
    a3 += static_cast<float>(x[xo + i + 3]) * static_cast<float>(wr[wo + i + 3]);
  }
  const float s = simd_sum((a0 + a1) + (a2 + a3));
  if (lane == 0) logits[row * E + e] = s;
"""
_logits_kernels = {}


def _logits_ok(self, x):
    ok = getattr(self, "_e_ok", None)
    if ok is None:
        gt = self.gate
        ok = self._e_ok = bool(type(gt) is nn.Linear and "bias" not in gt and gt.weight.dtype == mx.bfloat16
                               and gt.weight.shape[1] % 128 == 0)
    S = x.shape[1] if x.ndim == 3 else 0
    return (ok and x.ndim == 3 and x.shape[0] == 1 and x.dtype == mx.bfloat16
            and (S == 1 or bool(FLAGS.get("V") and S <= VMAX)))


def router_logits(self, x):
    """x [1, S, D] bf16 -> router logits [1, S, E] float32."""
    E, D = self.gate.weight.shape
    S = x.shape[1]
    if (E, D) not in _logits_kernels:
        _logits_kernels[(E, D)] = mx.fast.metal_kernel(
            name=f"qwen4_router_logits_{E}_{D}", input_names=["x", "wr"], output_names=["logits"],
            source=_LOGITS_SRC,
            header=f"constant constexpr int E = {E};\nconstant constexpr int D = {D};\nconstant constexpr int LW = {D // 32};\n")
    return _logits_kernels[(E, D)](inputs=[x, self.gate.weight], grid=(32, E, S), threadgroup=(32, 1, 1),
                                   output_shapes=[(1, S, E)], output_dtypes=[mx.float32])[0]


def _route(self, x):
    """(expert indices, routing weights)."""
    if FLAGS.get("E") and _logits_ok(self, x):
        logits = router_logits(self, x)
    else:
        logits = self.gate(x.astype(mx.float32))
    if FLAGS["R"]:
        return moe_route(logits, self.top_k)
    idx = mx.stop_gradient(mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k])
    return idx, mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)


def _shared(se, x):
    if hasattr(se, "_fused_gu"):
        g, u = mx.split(_qmm(x, se._fused_gu), se._fused_gu["offs"], axis=-1)
        return se.down_proj(nn.silu(g) * u)
    return se(x)


_orig_switch_call = MOE.SwitchGLU.__call__


def _switch_call(self, x, indices):
    if not hasattr(self, "_fused_gu"):
        return _orig_switch_call(self, x, indices)
    x = mx.expand_dims(x, (-2, -3))
    indices = mx.stop_gradient(indices)
    do_sort = indices.size >= 64
    idx, inv_order = indices, None
    if do_sort:
        x, idx, inv_order = MOE._gather_sort(x, indices)
    f = self._fused_gu
    lhs1 = lhs2 = None
    if not do_sort and FLAGS.get("I") and idx.size == idx.shape[-1]:
        # The lhs indices gather_qmm would build with Arange every step, as cached constants: x [.., 1, 1, D]
        # reads row 0 for every expert; the down projection's input [.., K, 1, H] reads row k for expert k.
        lhs1, lhs2 = _lhs_consts(idx.shape)
    gu = mx.gather_qmm(x, f["w"], f["s"], f["b"], lhs_indices=lhs1, rhs_indices=idx, transpose=True,
                       group_size=f["gs"], bits=f["bits"], mode=f["mode"], sorted_indices=do_sort)
    x_gate, x_up = mx.split(gu, f["offs"], axis=-1)
    act = self.activation(x_up, x_gate)
    if lhs2 is not None:
        d = self.down_proj
        x = mx.gather_qmm(act, d["weight"], d["scales"], d.get("biases"), lhs_indices=lhs2, rhs_indices=idx,
                          transpose=True, group_size=d.group_size, bits=d.bits, mode=d.mode, sorted_indices=False)
    else:
        x = self.down_proj(act, idx, sorted_indices=do_sort)
    if do_sort:
        x = MOE._scatter_unsort(x, inv_order, indices.shape)
    return x.squeeze(-2)


FLAGS = {"R": False}
VMAX = 16  # verify mode (FLAGS["V"]): forwards of up to this many tokens use the decode kernels
_lhs_cache = {}


def _lhs_consts(shape):
    if shape not in _lhs_cache:
        n = 1
        for s in shape[:-1]:
            n *= s
        K = shape[-1]
        assert n == 1, "constant lhs indices are for one token (decode)"
        a = mx.zeros(shape, dtype=mx.uint32)
        b = mx.arange(K, dtype=mx.uint32).reshape(shape)
        mx.eval(a, b)
        _lhs_cache[shape] = (a, b)
    return _lhs_cache[shape]


def _moe_call(self, x):
    idx, w = _route(self, x)
    out = (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
    return out + mx.sigmoid(self.shared_expert_gate(x)) * _shared(self.shared_expert, x)


# ------------------------------------------------------------------------------------------------ stage A (GDN)
# Kernel A (gdn_kernel_a.py: written for Qwen3.5/3.6 and bit-exact vs mlx_lm there). One change for Qwen4: its RMSNormGated gate is
# sigmoid(z) in float32 (output_gate_type "sigmoid"), not silu(z). Everything else (conv, normalize_qk, compute_g,
# sigmoid(b), the packed-btree recurrence, rms_norm with weight) is the same math in Qwen4's mlx_lm code.


def _kernel_a_text():
    import gdn_kernel_a
    return gdn_kernel_a.HDR_OPS, gdn_kernel_a.GDN_SRC


def _f32(x):
    import numpy as np
    return repr(float(np.float32(x))) + "f"


_gdn_kernels = {}


def _gdn_kernel(g, gate):
    Hk, Hv, Dk, Dv = g.n_k, g.n_v, g.dk, g.dv
    key = (Hk, Hv, Dk, Dv, gate)
    if key not in _gdn_kernels:
        assert Dk == 128 and Dv == 128 and Hv % Hk == 0 and g.conv_kernel_size == 4
        hdr_ops, src = _kernel_a_text()
        inv = Dk ** -0.5
        key_dim, val_dim = Hk * Dk, Hv * Dv
        conv = 2 * key_dim + val_dim
        defs = {"HK": Hk, "HV": Hv, "DK": Dk, "DV": Dv, "VPL": Dk // 4, "PPL": Dk // 16, "KEY": key_dim,
                "CONV": conv, "ZOFF": conv, "BOFF": conv + val_dim, "AOFF": conv + val_dim + Hv, "CONV_TAP3": 3}
        hdr = hdr_ops + "".join(f"constant constexpr int {k} = {v};\n" for k, v in defs.items())
        hdr += f"constant constexpr float QK_EPS = {_f32(1e-6 * inv ** 2)};\n"
        hdr += f"constant constexpr float NORM_EPS = {_f32(g.norm.eps)};\n"
        hdr += f"constant constexpr float Q_SCALE = {_f32(inv ** 2)};\nconstant constexpr float K_SCALE = {_f32(inv)};\n"
        old = "const float gate = zf * SigmoidOp{}(zf);"
        assert old in src, "kernel A source changed: gate line not found"
        if gate == "sigmoid":
            src = src.replace(old, "const float gate = SigmoidOp{}(zf);")
        src = src.replace("GATE_EXPR", "gate * static_cast<float>(xn)")
        _gdn_kernels[key] = mx.fast.metal_kernel(
            name=f"qwen4_gdn_decode_{gate}", input_names=["proj", "cst", "cw", "st", "A_log", "dt_bias", "nw"],
            output_names=["y", "cst_out", "st_out"], source=src, header=hdr)
    return _gdn_kernels[key]


def _gdn_eligible(self, x, mask, cache):
    B, S, _ = x.shape
    return (FLAGS.get("A") and B == 1 and (S == 1 or (FLAGS.get("V") and S <= VMAX)) and mask is None and cache is not None and cache[0] is not None
            and cache[1] is not None and getattr(cache, "lengths", None) is None and not self.training
            and hasattr(self, "_fused_in") and cache[1].dtype == mx.float32 and x.dtype == mx.bfloat16
            and cache[0].dtype == mx.bfloat16)


def _gdn_call_a(self, x, mask=None, cache=None):
    if not _gdn_eligible(self, x, mask, cache):
        return _gdn_call(self, x, mask, cache)
    S = x.shape[1]
    proj = _qmm(x, self._fused_in)
    k = _gdn_kernel(self, self.norm.activation)
    cst, st = cache[0], cache[1]
    ys, rec = [], []
    for t in range(S):  # verify (S > 1): one call per token, so the state after every token is kept for rollback
        y, cst, st = k(
            inputs=[proj if S == 1 else proj[:, t:t + 1], cst, self.conv1d.weight, st, self.A_log, self.dt_bias,
                    self.norm.weight],
            grid=(32, self.dv // 8, self.n_v), threadgroup=(32, self.dv // 8, 1),
            output_shapes=[(1, 1, self.n_v * self.dv), cst.shape, st.shape],
            output_dtypes=[proj.dtype, cst.dtype, st.dtype])
        ys.append(y)
        rec.append((cst, st))
    cache[0], cache[1] = cst, st
    if FLAGS.get("V"):
        cache._v_gdn = rec
    cache.advance(S)
    return self.out_proj(ys[0] if S == 1 else mx.concatenate(ys, axis=1))


# ------------------------------------------------------------------------------------------------ stage B
# MoE combine + the MLP hyper-connection inject, decode only, one kernel per layer. Reference (B = S = 1):
#   o = bf16(sum_j f32(y_j) * w_j)            (y_j bf16 expert outputs, w f32 routing weights)
#   moe = o + bf16(sigmoid(g) * shared)       (g: shared_expert_gate logit, bf16 ops)
#   h' = h + bf16(moe * inject_s)             for each hyper stream s (inject bf16)
# The f32 sum over the K experts runs sequentially, which is mx.sum's order for this axis (checked: 0 of 2048
# mismatches in f32). Every bf16 op is float(a) op float(b) rounded once to bf16, as MLX's bf16 binary ops are:
# MSL's native `bfloat` operators round differently (49 of 256 mismatches on the inject step when used directly).
_COMBINE_SRC = r"""
  const uint d = thread_position_in_grid.x;
  const uint r = thread_position_in_grid.y;  // token row
  float acc = 0.0f;
  for (int j = 0; j < K; ++j) acc += static_cast<float>(ye[(r * K + j) * D + d]) * w[r * K + j];
  const float o = static_cast<float>(static_cast<bfloat16_t>(acc));
  const float s = static_cast<float>(SigmoidOp{}(g[r]));
  const float sp = static_cast<float>(static_cast<bfloat16_t>(s * static_cast<float>(sh[r * D + d])));
  const float moe = static_cast<float>(static_cast<bfloat16_t>(o + sp));
  for (int t = 0; t < HC; ++t) {
    const float p = static_cast<float>(static_cast<bfloat16_t>(moe * static_cast<float>(inj[r * HC + t])));
    h_out[(r * HC + t) * D + d] = static_cast<bfloat16_t>(static_cast<float>(h[(r * HC + t) * D + d]) + p);
  }
"""
_combine_kernels = {}


def _combine_kernel(K, D, HC):
    key = (K, D, HC)
    if key not in _combine_kernels:
        hdr_ops, _ = _kernel_a_text()
        hdr = hdr_ops + f"constant constexpr int K = {K};\nconstant constexpr int D = {D};\nconstant constexpr int HC = {HC};\n"
        _combine_kernels[key] = mx.fast.metal_kernel(
            name=f"qwen4_moe_combine_inject_{K}_{D}_{HC}", input_names=["ye", "w", "g", "sh", "h", "inj"],
            output_names=["h_out"], source=_COMBINE_SRC, header=hdr)
    return _combine_kernels[key]


def _moe_parts(self, x):
    """SparseMoeBlock pieces before the combine: (expert outputs [.., K, D], weights [.., K] f32, shared-gate
    logit [.., 1], shared expert output [.., D])."""
    idx, w = _route(self, x)
    return self.switch_mlp(x, idx), w, self.shared_expert_gate(x), _shared(self.shared_expert, x)


_orig_layer_call = L.DecoderLayer.__call__


def _layer_call(self, h, *, mask, conv_mask, cache, ids):
    B, S, _ = h.shape
    verify = bool(FLAGS.get("V")) and B == 1 and S <= VMAX
    if self.ple is not None and verify and cache is not None and cache[2] is not None and not FLAGS.get("P"):
        # Verify: the PLE runs one token at a time, so its conv and n-gram state after every token is kept.
        assert conv_mask is None
        outs, rec = [], []
        for t in range(S):
            outs.append(self.ple(h[:, t:t + 1], ids[:, t:t + 1], cache, mask=None))
            rec.append((cache[2], cache[3]))
        cache._v_ple = rec
        h = h + (outs[0] if S == 1 else mx.concatenate(outs, axis=1))
        ple_done = True
    else:
        ple_done = False
    if not (FLAGS.get("B") and B == 1 and (S == 1 or verify) and h.dtype == mx.bfloat16):
        if ple_done:
            return _layer_rest(self, h, mask=mask, conv_mask=conv_mask, cache=cache)
        return _orig_layer_call(self, h, mask=mask, conv_mask=conv_mask, cache=cache, ids=ids)
    if self.ple is not None and not ple_done:
        h = h + self.ple(h, ids, cache, mask=conv_mask)
    x, inject = self.attn_hyper_connection(h)
    if self.layer_type == "linear_attention":
        x = self.linear_attn(x, conv_mask, cache)
    else:
        x = self.self_attn(x, mask, cache)
    # The inject stays its own two kernels. Measured 2026-12-04 on real decode: computing it inside the kernels
    # that read h (the MLP mixer's two and the combine) was 1.7% slower, and one custom kernel was no faster.
    h = L._inject(h, x, inject)
    x, inject = self.mlp_hyper_connection(h)
    ye, w, g, sh = _moe_parts(self.mlp, x)
    Kk, D = ye.shape[-2], ye.shape[-1]
    HC = inject.shape[-1]
    (h_out,) = _combine_kernel(Kk, D, HC)(
        inputs=[ye.reshape(-1), w.reshape(-1).astype(mx.float32), g.reshape(-1).astype(mx.bfloat16),
                sh.reshape(-1), h.reshape(-1), inject.reshape(-1).astype(mx.bfloat16)],
        grid=(D, S, 1), threadgroup=(min(D, 256), 1, 1), output_shapes=[(1, S, HC * D)], output_dtypes=[h.dtype])
    return h_out


def _layer_rest(self, h, *, mask, conv_mask, cache):
    """DecoderLayer after its PLE, stock ops."""
    x, inject = self.attn_hyper_connection(h)
    if self.layer_type == "linear_attention":
        x = self.linear_attn(x, conv_mask, cache)
    else:
        x = self.self_attn(x, mask, cache)
    h = L._inject(h, x, inject)
    x, inject = self.mlp_hyper_connection(h)
    return L._inject(h, self.mlp(x), inject)


# ------------------------------------------------------------------------------------------------ stage G
# GatedResidual after its up matmul, decode only, one kernel: mixed = mean_t(sigmoid(up_t) * normed_t) and
# inject = 2 * sigmoid(down_tail / hc). Rounding replicates MLX: each bf16 op is float op then one bf16 round;
# mean over the hc axis is a sequential bf16 sum (rounded after every add) then / hc (checked 0 of 8192 mismatches).
_MIX_SRC = r"""
  const uint d = thread_position_in_grid.x;
  const uint r = thread_position_in_grid.y;  // token row
  float acc = 0.0f;
  for (int t = 0; t < HC; ++t) {
    const bfloat16_t sg = SigmoidOp{}(up[(r * HC + t) * D + d]);
    const float p = static_cast<float>(static_cast<bfloat16_t>(static_cast<float>(sg) * static_cast<float>(nrm[(r * HC + t) * D + d])));
    acc = (t == 0) ? p : static_cast<float>(static_cast<bfloat16_t>(acc + p));
  }
  mixed[r * D + d] = static_cast<bfloat16_t>(acc / static_cast<float>(HC));
  if (COMBINE && d < HC) {
    const bfloat16_t q = static_cast<bfloat16_t>(static_cast<float>(tail[r * HC + d]) / static_cast<float>(HC));
    const bfloat16_t sq = SigmoidOp{}(q);
    inject[r * HC + d] = static_cast<bfloat16_t>(2.0f * static_cast<float>(sq));
  }
"""
_mix_kernels = {}


def _mix_kernel(D, HC, combine):
    key = (D, HC, combine)
    if key not in _mix_kernels:
        hdr_ops, _ = _kernel_a_text()
        hdr = hdr_ops + (f"constant constexpr int D = {D};\nconstant constexpr int HC = {HC};\n"
                         f"constant constexpr bool COMBINE = {'true' if combine else 'false'};\n")
        _mix_kernels[key] = mx.fast.metal_kernel(
            name=f"qwen4_hc_mix_{D}_{HC}_{int(combine)}", input_names=["up", "nrm", "tail"],
            output_names=["mixed", "inject"], source=_MIX_SRC, header=hdr)
    return _mix_kernels[key]


# ------------------------------------------------------------------------------------------------ stage M
# The whole GatedResidual in two kernels (stock: RMSNorm, weight multiply, down matmul, silu, up matmul, mix = 6
# kernels in a dependency chain; a decode step has 81 of them and the chain, not the bytes, is what costs).
#   KD  per output row of the down matmul, one threadgroup of (D/64 lanes, HC streams): each thread owns one
#       64-input quantization group. It first sums x^2 for the stream's RMS, then normalizes its inputs
#       (bf16(bf16(x * rs) * w), as mlx does in two steps), dots them with the 8-bit weights, and the threadgroup
#       sums the groups. Row < R: low = silu(down / HC). Row >= R: inject = 2 * sigmoid(down / HC).
#   KU  per output element d: the up matmul for the HC streams (R inputs each), sigmoid, times the normalized
#       input, then the sequential bf16 mean over the streams (as stage G).
# Both read the packed bytes mlx's quantized_matmul reads (affine: w = scale * q + bias). The sums run in float32
# in a fixed order that is not mlx's kernel order, so outputs can differ from stock in the last bf16 bit: this
# stage is checked by tolerance and by KL on the real weights, not bitwise.
_KD_SRC = r"""
  // Threadgroup (D/64 lanes, HC streams) = one thread per 64-input quantization group; it serves RPT output rows.
  const uint lane = thread_position_in_threadgroup.x;
  const uint t = thread_position_in_threadgroup.y;
  const uint row0 = threadgroup_position_in_grid.y * RPT;
  const uint r = thread_position_in_grid.z;
  const uint tid = t * GPS + lane;
  const uint base = t * D + lane * 64;
  const uint xo = r * HC * D + base;
  threadgroup float sq[GPS * HC];
  float xs[64];
  float ss = 0.0f;
  for (int i = 0; i < 64; ++i) { xs[i] = static_cast<float>(h[xo + i]); ss += xs[i] * xs[i]; }
  sq[tid] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ms = 0.0f;
  for (int l = 0; l < GPS; ++l) ms += sq[t * GPS + l];
  const float rs = metal::precise::rsqrt(ms / static_cast<float>(D) + EPS);
  float sum = 0.0f;
  for (int i = 0; i < 64; ++i) {
    const float n0 = static_cast<float>(static_cast<bfloat16_t>(xs[i] * rs));
    xs[i] = static_cast<float>(static_cast<bfloat16_t>(n0 * static_cast<float>(nw[base + i])));
    sum += xs[i];
  }
  threadgroup float part[RPT * GPS * HC];
  for (int k = 0; k < RPT; ++k) {
    const uint row = row0 + k;
    if (row >= ROWS) break;
    const uint wo = row * (HC * D / 4) + base / 4;
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const uint w4 = wq[wo + i];
      acc += xs[4 * i] * static_cast<float>(w4 & 0xff) + xs[4 * i + 1] * static_cast<float>((w4 >> 8) & 0xff)
           + xs[4 * i + 2] * static_cast<float>((w4 >> 16) & 0xff) + xs[4 * i + 3] * static_cast<float>(w4 >> 24);
    }
    const uint g = row * (GPS * HC) + tid;
    part[k * GPS * HC + tid] = static_cast<float>(sc[g]) * acc + static_cast<float>(bi[g]) * sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (row0 == 0 && lane == 0) rsq[r * HC + t] = rs;
  if (tid < RPT && row0 + tid < ROWS) {
    const uint row = row0 + tid;
    float o = 0.0f;
    for (int l = 0; l < GPS * HC; ++l) o += part[tid * GPS * HC + l];
    const bfloat16_t ob = static_cast<bfloat16_t>(o);
    const bfloat16_t q = static_cast<bfloat16_t>(static_cast<float>(ob) / static_cast<float>(HC));
    const bfloat16_t sg = SigmoidOp{}(q);
    // low holds the bf16 value silu(down / HC), stored as float for the next kernel.
    if (row < R) low[r * R + row] = static_cast<float>(static_cast<bfloat16_t>(static_cast<float>(q) * static_cast<float>(sg)));
    else inject[r * HC + (row - R)] = static_cast<bfloat16_t>(2.0f * static_cast<float>(sg));
  }
"""
_KU_SRC = r"""
  // Threadgroup (64 outputs, HC streams): one thread per up-matmul output; stream 0's thread then mixes.
  const uint dl = thread_position_in_threadgroup.x;
  const uint t = thread_position_in_threadgroup.y;
  const uint d = thread_position_in_grid.x;
  const uint r = thread_position_in_grid.z;
  const uint o = t * D + d;
  const uint tig = t * 64 + dl;
  threadgroup float ls[R / 64];
  if (tig < R / 64) {
    float s = 0.0f;
    for (int j = 0; j < 64; ++j) s += low[r * R + tig * 64 + j];
    ls[tig] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float up = 0.0f;
  for (int g = 0; g < R / 64; ++g) {
    float a = 0.0f;
    for (int j = 0; j < 16; ++j) {
      const uint w4 = wq[o * (R / 4) + g * 16 + j];
      const uint lo = r * R + g * 64 + 4 * j;
      a += low[lo] * static_cast<float>(w4 & 0xff) + low[lo + 1] * static_cast<float>((w4 >> 8) & 0xff)
         + low[lo + 2] * static_cast<float>((w4 >> 16) & 0xff) + low[lo + 3] * static_cast<float>(w4 >> 24);
    }
    up += static_cast<float>(sc[o * (R / 64) + g]) * a + static_cast<float>(bi[o * (R / 64) + g]) * ls[g];
  }
  const bfloat16_t sg = SigmoidOp{}(static_cast<bfloat16_t>(up));
  const float n0 = static_cast<float>(static_cast<bfloat16_t>(static_cast<float>(h[(r * HC + t) * D + d]) * rsq[r * HC + t]));
  const float n = static_cast<float>(static_cast<bfloat16_t>(n0 * static_cast<float>(nw[o])));
  threadgroup float pv[64 * HC];
  pv[tig] = static_cast<float>(static_cast<bfloat16_t>(static_cast<float>(sg) * n));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    float acc = pv[dl];
    for (int u = 1; u < HC; ++u) acc = static_cast<float>(static_cast<bfloat16_t>(acc + pv[u * 64 + dl]));
    mixed[r * D + d] = static_cast<bfloat16_t>(acc / static_cast<float>(HC));
  }
"""
_mixer_kernels = {}
RPT = 8  # output rows of the down matmul per threadgroup


def _mixer_ok(self):
    ok = getattr(self, "_m_ok", None)
    if ok is None:
        dn, up = self.input_mix_weight_down, self.input_mix_weight_up
        ok = self._m_ok = bool(
            isinstance(dn, nn.QuantizedLinear) and isinstance(up, nn.QuantizedLinear)
            and all((m.bits, m.group_size, m.mode) == (8, 64, "affine") and "bias" not in m for m in (dn, up))
            and self.d % 64 == 0 and self.lowrank % 64 == 0 and self.d // 64 * self.hc <= 1024
            and dn.scales.dtype == mx.bfloat16 and self.hc_norm.weight.dtype == mx.bfloat16)
    return ok


def _mixer_call(self, hyper):
    D, HC, R = self.d, self.hc, self.lowrank
    dn, up = self.input_mix_weight_down, self.input_mix_weight_up
    rows = dn.weight.shape[0]
    rpt = min(RPT, D // 64 * HC)  # the threads of one threadgroup also write its rows
    key = (D, HC, R, rows, self.hc_norm.eps)
    if key not in _mixer_kernels:
        hdr_ops, _ = _kernel_a_text()
        hdr = hdr_ops + "".join(f"constant constexpr int {k} = {v};\n" for k, v in
                                {"D": D, "HC": HC, "R": R, "GPS": D // 64, "ROWS": rows, "RPT": rpt}.items())
        hdr += f"constant constexpr float EPS = {_f32(self.hc_norm.eps)};\n"
        _mixer_kernels[key] = (
            mx.fast.metal_kernel(name=f"qwen4_hc_down_{D}_{HC}_{R}_{rows}", input_names=["h", "nw", "wq", "sc", "bi"],
                                 output_names=["low", "inject", "rsq"], source=_KD_SRC, header=hdr),
            mx.fast.metal_kernel(name=f"qwen4_hc_up_{D}_{HC}_{R}",
                                 input_names=["low", "wq", "sc", "bi", "h", "nw", "rsq"], output_names=["mixed"],
                                 source=_KU_SRC, header=hdr))
    kd, ku = _mixer_kernels[key]
    S = hyper.shape[1]
    low, inject, rsq = kd(inputs=[hyper, self.hc_norm.weight, dn.weight, dn.scales, dn.biases],
                          grid=(D // 64, HC * -(-rows // rpt), S), threadgroup=(D // 64, HC, 1),
                          output_shapes=[(S, R), (1, S, HC), (S, HC)],
                          output_dtypes=[mx.float32, hyper.dtype, mx.float32])
    (mixed,) = ku(inputs=[low, up.weight, up.scales, up.biases, hyper, self.hc_norm.weight, rsq],
                  grid=(D, HC, S), threadgroup=(64, HC, 1), output_shapes=[(1, S, D)],
                  output_dtypes=[hyper.dtype])
    return (mixed, inject) if self.use_combine else mixed


_orig_gr_call = L.GatedResidual.__call__


def _gr_call(self, hyper):
    lead = hyper.shape[:-1]
    S = lead[1] if len(lead) == 2 else 0
    if (FLAGS.get("M") and hyper.dtype == mx.bfloat16 and len(lead) == 2 and lead[0] == 1
            and (S == 1 or (FLAGS.get("V") and S <= VMAX)) and not self.training and _mixer_ok(self)):
        return _mixer_call(self, hyper)
    if not (FLAGS.get("G") and hyper.dtype == mx.bfloat16 and len(lead) == 2 and lead[0] == 1
            and (S == 1 or (FLAGS.get("V") and S <= VMAX))):
        return _GR_FALLBACK[0](self, hyper)
    normed = self.hc_norm(hyper)
    down = self.input_mix_weight_down(normed)
    w = _silu_div(down[..., : self.lowrank], self.hc)
    up = self.input_mix_weight_up(w)
    tail = down[..., self.lowrank:] if self.use_combine else mx.zeros((self.hc,), dtype=hyper.dtype)
    mixed, inject = _mix_kernel(self.d, self.hc, self.use_combine)(
        inputs=[up.reshape(-1), normed.reshape(-1), tail.reshape(-1)], grid=(self.d, S, 1),
        threadgroup=(min(self.d, 256), 1, 1), output_shapes=[(1, S, self.d), (1, S, self.hc)],
        output_dtypes=[hyper.dtype, hyper.dtype])
    return (mixed, inject) if self.use_combine else mixed


@mx.compile
def _silu_div(x, hc):
    return nn.silu(x / hc)


_GR_FALLBACK = [_orig_gr_call]


# ------------------------------------------------------------------------------------------------ stage C


def _compile_gated_residual():
    """GatedResidual.__call__ with the elementwise chains compiled; the two matmuls stay quantized_matmul calls."""

    @mx.compile
    def mix_a(down, lowrank, hc):
        return nn.silu(down[..., :lowrank] / hc)

    @mx.compile
    def mix_b(up, normed, inject_logits, hc, d):
        w = mx.sigmoid(up).reshape(*up.shape[:-1], hc, d)
        mixed = (w * normed.reshape(*normed.shape[:-1], hc, d)).mean(axis=-2)
        return mixed, 2 * mx.sigmoid(inject_logits / hc)

    @mx.compile
    def mix_b_nocombine(up, normed, hc, d):
        w = mx.sigmoid(up).reshape(*up.shape[:-1], hc, d)
        return (w * normed.reshape(*normed.shape[:-1], hc, d)).mean(axis=-2)

    def call(self, hyper):
        normed = self.hc_norm(hyper)
        down = self.input_mix_weight_down(normed)
        w = mix_a(down, self.lowrank, self.hc)
        up = self.input_mix_weight_up(w)
        if not self.use_combine:
            return mix_b_nocombine(up, normed, self.hc, self.d)
        return mix_b(up, normed, down[..., self.lowrank:], self.hc, self.d)

    return call


@mx.compile
def _inject_c(hyper, x, inject):
    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


# ------------------------------------------------------------------------------------------------ stage P
# The PLE's n-gram embedding: stock hashes the last n tokens with int64 ops, then reads each head's quantized
# table with three gathers and a dequantize (81 kernels for 16 heads). Here one kernel per n-gram order does the
# hash, the row lookups and the dequantize for all of that order's heads (a Metal kernel binds at most 31
# buffers, and a head needs 3). The PLE also takes S tokens at once in verify mode: the state after each token is
# a slice of what the batched call computes anyway.
_PLE_SRC = r"""
  const uint j = thread_position_in_grid.x;   // element of the head's embedding
  const uint hd = thread_position_in_grid.y;  // head within this n-gram order
  const uint r = thread_position_in_grid.z;   // token
  // hist: the NM1 tokens before the new ones, then the new tokens.
  long last = (long)hist[r + NM1 - 1];
  ulong mixed = (ulong)((long)hist[r + NM1]) * MULT[0] ^ (ulong)last * MULT[1];
  for (int s = 2; s <= ORDER; ++s) {
    const long older = (long)hist[r + NM1 - s];
    last = (last == EOS) ? EOS : older;  // tokens before an EOS read as EOS
    mixed ^= (ulong)last * MULT[s];
  }
  const long size = SIZES[hd];
  long rowl = (long)mixed % size;
  if (rowl < 0) rowl += size;
  const ulong row = (ulong)rowl;
  const uint g = j / GS;
  uint word; bfloat16_t sc; bfloat16_t bi;
  switch (hd) {
CASES
  }
  const uint q = (word >> (4 * (j & 7))) & 0xf;
  out[(r * HPN + hd) * DH + j] = DEQUANT;
"""
_ple_kernels = {}
PLE_DEQUANT = "sc * static_cast<bfloat16_t>(q) + bi"


def _u64(v):
    v = int(v) & ((1 << 64) - 1)
    return f"((ulong({v >> 32}u) << 32) | ulong({v & 0xFFFFFFFF}u))"


def _ple_embed_ok(emb):
    return (all(isinstance(t, nn.QuantizedEmbedding) and (t.bits, t.group_size, t.mode) == (4, 32, "affine")
                and t.get("biases") is not None and t.scales.dtype == mx.bfloat16 for t in emb.ngram_embedding)
            and 3 * emb.heads_per_ngram + 2 <= 31 and emb.ngram_embedding[0].weight.shape[1] * 8 % 32 == 0)


def _ple_embed(emb, history, S):
    """history [1, n-1+S] int32 -> the n-gram embedding of the S new tokens, [1, S, heads * dims]."""
    hpn, n = emb.heads_per_ngram, emb.ngram_size
    dh = emb.ngram_embedding[0].weight.shape[1] * 8
    key = id(emb)
    if key not in _ple_kernels:
        mults, sizes = emb._mults.tolist(), emb._sizes.tolist()
        ks = []
        for order in range(1, n):
            lo = (order - 1) * hpn
            cases = "".join(
                f"    case {h}: word = w{h}[row * WPR + (j >> 3)]; sc = s{h}[row * NG + g]; bi = b{h}[row * NG + g]; break;\n"
                for h in range(hpn))
            hdr = "".join(f"constant constexpr int {k} = {v};\n" for k, v in
                          {"NM1": n - 1, "ORDER": order, "HPN": hpn, "DH": dh, "GS": 32, "WPR": dh // 8,
                           "NG": dh // 32}.items())
            hdr += f"constant constexpr long EOS = {int(emb.eos_token_id)};\n"
            hdr += "constant ulong MULT[%d] = {%s};\n" % (order + 1, ", ".join(_u64(m) for m in mults[: order + 1]))
            hdr += "constant long SIZES[%d] = {%s};\n" % (hpn, ", ".join(str(int(v)) for v in sizes[lo: lo + hpn]))
            names = ["hist"] + [f"{c}{h}" for h in range(hpn) for c in "wsb"]
            ks.append(mx.fast.metal_kernel(
                name=f"qwen4_ple_ngram_{order}_{hpn}_{dh}", input_names=names, output_names=["out"],
                source=_PLE_SRC.replace("CASES\n", cases).replace("DEQUANT", PLE_DEQUANT), header=hdr))
        _ple_kernels[key] = ks
    outs = []
    for order, k in enumerate(_ple_kernels[key], 1):
        tabs = emb.ngram_embedding[(order - 1) * hpn: order * hpn]
        (o,) = k(inputs=[history] + [a for t in tabs for a in (t.weight, t.scales, t.biases)],
                 grid=(dh, hpn, S), threadgroup=(min(dh, 256), 1, 1), output_shapes=[(1, S, hpn * dh)],
                 output_dtypes=[mx.bfloat16])
        outs.append(o)
    return mx.concatenate(outs, axis=-1)


_orig_ple_call = L.PLELayer.__call__


def _ple_call(self, hidden, ids, cache=None, *, mask=None):
    emb = self.ple_embedding
    S = ids.shape[1]
    if not (FLAGS.get("P") and mask is None and cache is not None and cache[2] is not None
            and cache[3] is not None and getattr(cache, "lengths", None) is None and hidden.shape[0] == 1
            and (S == 1 or (FLAGS.get("V") and S <= VMAX)) and not self.training
            and hidden.dtype == mx.bfloat16 and _ple_embed_ok(emb)):
        return _orig_ple_call(self, hidden, ids, cache, mask=mask)
    n, eos = emb.ngram_size, emb.eos_token_id
    history = mx.concatenate([cache[3] ^ eos, ids], axis=1)
    e = _ple_embed(emb, history.astype(mx.int32), S)

    key = self.norm_key(self.key_proj(e))
    key = key.reshape(*key.shape[:-1], self.hc, self.d)
    value = self.value_proj(e)
    query = self.norm_query(hidden)
    query = query.reshape(*query.shape[:-1], self.hc, self.d)
    gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.d)
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated = mx.sigmoid(gate) * value[..., None, :]
    gated = gated.reshape(*gated.shape[:-2], -1)

    nst = self.short_conv_state_len
    full = mx.concatenate([cache[2], self.norm_conv(gated)], axis=1)
    if FLAGS.get("V"):
        # State after each token: what a one-token call would have left.
        cache._v_ple = [(mx.contiguous(full[:, t + 1: t + 1 + nst]), history[:, t + 1: t + n] ^ eos)
                        for t in range(S)]
    cache[2] = L._keep_last(full, n=nst, lengths=None)
    cache[3] = L._keep_last(history, n=n - 1, lengths=None) ^ eos
    return gated + nn.silu(self.conv1d(full))


# ------------------------------------------------------------------------------------------------ patch


def fuse_layer(layer):
    """Stage F for one DecoderLayer; returns the number of matmuls removed."""
    import weakref
    if layer.layer_type == "linear_attention":
        g = layer.linear_attn
        g._fused_in = _cat([g.in_proj_qkv, g.in_proj_z, g.in_proj_b, g.in_proj_a], 0)
    else:
        at = layer.self_attn
        at._fused_qkvi = _cat([at.q_proj, at.k_proj, at.v_proj, at.indexer.index_qk_proj], 0)
        at.indexer.index_qk_proj = _Stash()
        for slot, name in enumerate(("q_proj", "k_proj", "v_proj")):
            p = _Pre(slot)
            p._owner = weakref.ref(at)
            setattr(at, name, p)
    se = layer.mlp.shared_expert
    se._fused_gu = _cat([se.gate_proj, se.up_proj], 0)
    sw = layer.mlp.switch_mlp
    sw._fused_gu = _cat([sw.gate_proj, sw.up_proj], 1)
    return 5


def patch(model, F=True, R=True, C=True, A=False, B=False, G=False, I=False, M=False, P=False, E=False):
    done = {"F": 0, "R": R, "C": C, "A": A and F, "B": B, "G": G, "I": I and F, "M": M, "P": P, "E": E}
    FLAGS["M"] = M
    FLAGS["P"] = P
    FLAGS["E"] = E
    L.PLELayer.__call__ = _ple_call
    FLAGS["I"] = I and F  # constant lhs indices ride on the fused gate|up path
    FLAGS["R"] = R
    FLAGS["A"] = A and F  # kernel A takes the fused in_proj output
    FLAGS["B"] = B
    FLAGS["G"] = G
    L.GatedDeltaNet.__call__ = _gdn_call_a
    L.DecoderLayer.__call__ = _layer_call
    L.Attention.__call__ = _attn_call
    L.SparseMoeBlock.__call__ = _moe_call
    MOE.SwitchGLU.__call__ = _switch_call
    if F:
        for layer in model.layers:
            done["F"] += fuse_layer(layer)
    _GR_FALLBACK[0] = _compile_gated_residual() if C else _orig_gr_call
    L.GatedResidual.__call__ = _gr_call
    if C:
        L._inject = _inject_c
    return done
