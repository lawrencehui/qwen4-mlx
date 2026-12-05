"""MLX port of the alesha-pro/Strata `qwen4-opt` decode ideas, for mlx_lm's qwen4_exp (Qwen4-35B-A3B).

The CUDA fork (README, 2026-12-04) does three things for batch-1 decode on an RTX 3090:
  1. a fused 256x8 router (+ resident expert planner) in one kernel launch,
  2. sm_86 kernel fusion and defaults (fused quantized GEMVs, in-place q8, fused GDN / bf16 GEMV paths),
  3. a native MTP draft head packed with Q4_0 experts and a 40.5K English draft vocabulary.
The planner is moot here (all experts are resident in unified memory). This module ports 1 and 2:

  stage F (exact, since 2026-12-05 at every row count: a member that mlx would sum with another kernel than the
    fused weight runs on its own bytes, _qmm_both): one quantized matmul where several read the same input
    GatedDeltaNet  in_proj_qkv | in_proj_z | in_proj_b | in_proj_a          4 -> 1   (30 layers, 8-bit g64)
    Attention      q_proj | k_proj | v_proj | indexer.index_qk_proj          4 -> 1   (10 layers, 8-bit g64)
    shared expert  gate_proj | up_proj                                       2 -> 1   (40 layers, 8-bit g128)
    experts        switch gate_proj | up_proj (gather_qmm)                   2 -> 1   (40 layers, 4-bit g64)
  stage R (exact since 2026-12-05; ~ the fork's route kernel): one Metal kernel takes the router logits and
    does top-8 of 256 (argpartition's order) + softmax over the 8 picked logits in mlx's softmax arithmetic.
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
  stage X (exact)  the experts' gate|up + SwiGLU and their down projection as two direct kernels that do mlx's
                   qmv_fast sums in mlx's order (no gather_qmm, no [K, 2H] intermediate); also in verify mode
  stage S (exact)  one decode token: the shared expert's gate|up + SwiGLU and the shared-gate logit in one kernel
  stage D (exact)  one decode token: expert down + shared down + combine + inject in one kernel
Prefill stages (qwen4_prefill.py), for a prompt chunk; everything above except F and C is decode-only:
  stage Y (float)  the experts as two direct block-multiply kernels on the packed 4-bit weights, per expert tile
  stage Q (exact)  every dense quantized matmul (Gated DeltaNet in/out, attention, shared expert, mixers) as
                   dequantize + mlx's float matmul, where that is bitwise mx.quantized_matmul
  stage H (exact)  stage P's n-gram kernels for a prompt chunk of any length
  stage T (exact)  the Gated DeltaNet recurrence in another thread layout (qwen4_prefill.py), 2.6x the stock kernel
  stage K (exact)  stage B's combine kernel and stage G's mixer-tail kernel on a prompt chunk
  stage U (exact)  Gated DeltaNet glue around the recurrence in two kernels; no gain in the model, left off
  stage Z (exact)  the experts of a long prompt chunk on mlx's own gather kernel with 32 x 64 tiles (from 40 rows
                   per expert; stage Y, where on, takes the call first)
"exact" = unpatched mlx-lm's bits on the real model: exact_audit.py compares logits and every cache state after
prompts, decode steps and chunks of 2 to 513 tokens (README, "Bitwise against unpatched mlx-lm"). Until
2026-12-05 it meant the tiny-model tests only, and stages R, B, D and F did not hold on the real model.
"float" = float sums in another order than mlx's kernels, checked by tolerance on the tiny model and by KL on the
real weights. set_profile("exact" | "fast") switches the float stages (and stage F's fuse-everything mode).
Measured on real decode (README, "Stage X, and where the ceiling is"): X is a gain; S and D are exact but do not
change the speed, so the benchmark scripts leave them off.

patch(model, F=True, R=True, C=True, ...) -> dict of what was applied. The patch is one-way (reload the model to
compare variants), but every stage except F and C has a FLAGS key that can be switched at run time
(ab_decode.py, ab_prefill.py, exact_audit.py).
"""
import math

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.kernels.gated_delta import gated_delta_kernel
from mlx_lm.layers import moe as MOE
from mlx_lm.layers.recurrent import compute_g, gated_delta_update, normalize_qk
from mlx_lm.models.qwen4_exp import layers as L

import qwen4_prefill as PF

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
    # Dense weights: the small members stay as their own arrays too (0.1 GB over the model), for the row counts
    # where mlx would sum them with another kernel than the fused weight (_qmm_both).
    keep = {i: (m.weight, m.scales, m.get("biases")) for i, m in enumerate(mods)
            if axis == 0 and m.weight.shape[0] <= KEEP_MAX_OUT}
    for m in mods:  # the fused copy replaces them
        m.weight = mx.zeros((0,), dtype=m.weight.dtype)
        m.scales = mx.zeros((0,), dtype=m.scales.dtype)
        if m.get("biases") is not None:
            m.biases = mx.zeros((0,), dtype=m.biases.dtype)
    out = {"w": w, "s": s, "b": b, "gs": m0.group_size, "bits": m0.bits, "mode": m0.mode, "offs": offs}
    if axis == 0:
        out.update(edges=[0] + offs + [sum(sizes)], keep=keep, bad={})
    return out


# Stage F and the bits of unpatched mlx-lm. A fused weight computes, per output, the sum the member projection
# computes; which of mlx's kernels does it, and so in which order, depends on the row count M and on the number of
# outputs N, and fusing changes N. Measured 2026-12-05 (probes/fuse_routes.py, exact_audit.py): for M = 1 and 2
# the fused result is the members' on every weight; from 3 rows up the small members differ, and the large ones
# at 17 to 64 rows. _qroute() mirrors mlx's choice (quantized.cpp: dispatch_qmm_t, use_qmv_mma,
# get_qmv_batch_limit, qmm_splitk; github.com/ml-explore/mlx main, read 2026-12-05) for the GPUs without the
# M5's matrix kernels, and _qmm_both() runs a member on its own bytes wherever its route is not the fused one's.
# selftest_f() checks that against the members at load, with float32 inputs (where another order shows in most
# elements) as well as bf16, and switches fusing off for every forward of 2 rows or more if anything differs.
KEEP_MAX_OUT = 1024
_ARCH = [None]


def _arch():
    if _ARCH[0] is None:
        import re
        m = re.search(r"g(\d+)([a-z])$", str(mx.device_info().get("architecture", "")))
        _ARCH[0] = (int(m.group(1)), m.group(2)) if m else (0, "")
    return _ARCH[0]


def _qmv_limit(D, O):
    """mlx's get_qmv_batch_limit: from this many rows a transposed quantized matmul is a matrix-matrix product."""
    gen, size = _arch()
    small, mid = D <= 2048 and O <= 2048, D <= 4096 and O <= 4096
    if gen >= 17 and size != "d":
        return 33 if small else 25 if mid else 13
    if gen >= 15 and size != "d":
        return 13 if small else 15 if mid else 13
    if size == "d":
        return 32 if small else 18 if mid else 12
    if gen >= 13:
        return 14 if small else 10 if mid else (7 if (gen == 13 and size == "s") else 6)
    return 18 if small else 12 if mid else 10


def _qroute(M, N, K, bits, gs):
    """A key for how mlx sums one output of an affine transposed quantized matmul of M rows, N outputs, K inputs:
    two shapes with equal keys give the same bits per output."""
    gen, size = _arch()
    if M <= 16 and M >= (4 if (size == "d" or gen >= 15) else 3) and K % 128 == 0 and bits in (2, 3, 4, 5, 6, 8):
        if size == "d" and gen >= 15:
            mma = N >= 4096 and K >= 4096 and N % 16 == 0
        else:
            mma = N >= 512 and K >= 512 and N * K >= (1 << (20 if gen >= 15 else 21)) and N % 16 == 0
        if mma:
            return ("mma",)  # affine_qmv_mma: the block multiply on a few rows
    if M >= _qmv_limit(K, N):
        split = max(1, 512 // (-(-N // 32) * -(-M // 32)))  # qmm_splitk: partitions of the sum over K
        ka = max(gs, 32)
        split = min(split, K // ka)
        while split > 1 and K % (split * ka):
            split -= 1
        return ("qmm", split)
    return ("qmv",)  # one row at a time


def _bad_members(M, f):
    """The members of a fused dense weight that mlx would sum in another order than the fused weight, at M rows."""
    if FLAGS.get("F_FUSE_ALL"):  # measurement only (ab_prefill.py arm letter f): always fused, not mlx-lm's bits
        return ()
    bad = f["bad"].get(M)
    if bad is None:
        e = f["edges"]
        K = f["w"].shape[1] * 32 // f["bits"]
        safe = FLAGS.get("F_SAFE", 0)
        if safe and M >= (1 if safe > 1 else 2):
            bad = tuple(range(len(e) - 1))
        else:
            ref = _qroute(M, e[-1], K, f["bits"], f["gs"])
            bad = tuple(i for i in range(len(e) - 1) if _qroute(M, e[i + 1] - e[i], K, f["bits"], f["gs"]) != ref)
        f["bad"][M] = bad
    return bad


def _fused(x, f):
    if FLAGS.get("Q") and f["mode"] == "affine" and PF.q_ok(x, f["w"], f["s"], f["b"], f["gs"], f["bits"]):
        return PF.q_mm(x, f["w"], f["s"], f["b"], f["gs"], f["bits"])  # a prompt chunk: dequantize + float matmul
    return mx.quantized_matmul(x, f["w"], f["s"], f["b"], transpose=True, group_size=f["gs"], bits=f["bits"],
                               mode=f["mode"])


def _member(x, f, i):
    """Member i of a fused weight as unpatched mlx-lm runs it: the stock op on the member's own bytes."""
    lo, hi = f["edges"][i], f["edges"][i + 1]
    w, s, b = f["keep"].get(i) or (f["w"][lo:hi], f["s"][lo:hi], None if f["b"] is None else f["b"][lo:hi])
    return mx.quantized_matmul(x, w, s, b, transpose=True, group_size=f["gs"], bits=f["bits"], mode=f["mode"])


def _qmm_both(x, f):
    """-> (the fused output or None, the members' outputs, the members that were run on their own). Every member
    output has the bits unpatched mlx-lm gives that projection; the fused output has them outside the members
    listed as run on their own."""
    if "edges" not in f or f["mode"] != "affine":
        return _fused(x, f), None, ()
    bad = _bad_members(x.size // x.shape[-1], f)
    n = len(f["edges"]) - 1
    if len(bad) == n or any(i not in f["keep"] for i in bad):
        return None, [_member(x, f, i) for i in range(n)], tuple(range(n))
    whole = _fused(x, f)
    parts = mx.split(whole, f["offs"], axis=-1)
    for i in bad:
        parts[i] = _member(x, f, i)
    return whole, parts, bad


def _qmm_parts(x, f):
    """The member projections of a fused weight for x, as a list."""
    whole, parts, _ = _qmm_both(x, f)
    return parts if parts is not None else mx.split(whole, f["offs"], axis=-1)


def _qmm(x, f):
    """All member projections of a fused weight side by side (a copy where a member ran on its own)."""
    whole, parts, bad = _qmm_both(x, f)
    return whole if not bad else mx.concatenate(parts, axis=-1)


class QuantizedLinear(nn.QuantizedLinear):
    """nn.QuantizedLinear whose call sends a prompt chunk through stage Q (bitwise the same). _q_sites() gives this
    class to the model's own quantized linears; it keeps the name so that checks on the type name still hold."""

    def __call__(self, x):
        if FLAGS.get("Q") and PF.q_ok(x, self.weight, self.scales, self.get("biases"), self.group_size, self.bits):
            return PF.q_mm(x, self.weight, self.scales, self.biases, self.group_size, self.bits)
        return nn.QuantizedLinear.__call__(self, x)


def _q_sites(model):
    """Stage Q's reach: give every plain affine quantized linear of the model (no bias; the ones stage F fused
    away are empty) the class above, and return one (w, scales, biases, group_size, bits) per distinct dense
    weight shape a prompt chunk can meet, those linears and the fused projections, for the self-test."""
    sites = {}

    def add(w, s, b, gs, bits):
        if b is not None and w.ndim == 2 and w.size:
            sites.setdefault((w.shape[0], w.shape[1] * 32 // bits, gs, bits), (w, s, b, gs, bits))

    for _, m in model.named_modules():
        if (type(m) in (nn.QuantizedLinear, QuantizedLinear) and "bias" not in m and m.mode == "affine"
                and m.weight.size):
            m.__class__ = QuantizedLinear
            add(m.weight, m.scales, m.get("biases"), m.group_size, m.bits)
        for k in ("_fused_in", "_fused_qkvi", "_fused_gu"):
            f = getattr(m, k, None)
            if isinstance(f, dict) and f.get("mode") == "affine":
                add(f["w"], f["s"], f["b"], f["gs"], f["bits"])
    return list(sites.values())


# ------------------------------------------------------------------------------------------------ GatedDeltaNet


def _gdn_chunk_ok(self, x, mask, cache):
    """A prompt chunk that stage U's two kernels can take."""
    B, S, _ = x.shape
    return (FLAGS.get("U") and B == 1 and S >= PF.T_MIN_TOKENS and mask is None and not self.training
            and x.dtype == mx.bfloat16 and (cache is None or getattr(cache, "lengths", None) is None)
            and PF.u_static(self) and mx.default_device() == mx.gpu
            and not {0, 1} & set(_bad_members(S, self._fused_in))  # qkv and z are read from the fused output
            and (cache is None or cache[0] is None or cache[0].dtype == mx.bfloat16)
            and (cache is None or cache[1] is None or cache[1].dtype == mx.float32))


def _gdn_chunk(self, x, cache):
    """GatedDeltaNet on a prompt chunk: in-proj, stage U's prep kernel, the recurrence, stage U's norm kernel,
    out-proj. Bitwise the stock ops (selftest_u at load)."""
    S = x.shape[1]
    proj, parts, _ = _qmm_both(x, self._fused_in)
    cst = cache[0] if (cache is not None and cache[0] is not None) else mx.zeros(
        (1, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype)
    q, k, v, beta, g = PF.u_prep(self, proj, cst, parts[2], parts[3])
    if cache is not None:  # the last 3 rows of [conv state; projections]: S >= 17 here
        cache[0] = mx.contiguous(proj[:, S - (self.conv_kernel_size - 1):, : self.conv_dim])
    state = cache[1] if (cache is not None and cache[1] is not None) else mx.zeros(
        (1, self.n_v, self.dv, self.dk), dtype=mx.float32)
    if FLAGS.get("T") and PF.t_ok(q, k, v, g, beta, state, None):
        y, state = PF.t_recur(q, k, v, g, beta, state)
    else:
        y, state = gated_delta_kernel(q, k, v, g, beta, state, None)
    if cache is not None:
        cache[1] = state
        cache.advance(S)
    return self.out_proj(PF.u_norm(self, y, proj))


def _gdn_call(self, x, mask=None, cache=None):
    B, S, _ = x.shape
    if _gdn_chunk_ok(self, x, mask, cache):
        return _gdn_chunk(self, x, cache)
    if hasattr(self, "_fused_in"):
        mixed_qkv, z, b, a = _qmm_parts(x, self._fused_in)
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
    out, state = _recur(q, k, v, a, b, self.A_log, self.dt_bias, state, mask, not self.training)
    if cache is not None:
        cache[1] = state
        cache.advance(S)
    return self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))


def _recur(q, k, v, a, b, A_log, dt_bias, state, mask, use_kernel):
    """mlx_lm's gated_delta_update; a prompt chunk runs the recurrence in stage T's thread layout (same bits)."""
    if (FLAGS.get("T") and use_kernel and mask is None and k.shape[-1] == 128 and k.shape[1] >= PF.T_MIN_TOKENS
            and mx.default_device() == mx.gpu):
        beta, g = mx.sigmoid(b), compute_g(A_log, a, dt_bias)
        st = state if state is not None else mx.zeros((q.shape[0], *v.shape[2:], q.shape[-1]), dtype=mx.float32)
        if PF.t_ok(q, k, v, g, beta, st, mask):
            return PF.t_recur(q, k, v, g, beta, st)
    return gated_delta_update(q, k, v, a=a, b=b, A_log=A_log, dt_bias=dt_bias, state=state, mask=mask,
                              use_kernel=use_kernel)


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
    q_all, k_all, v_all, qk_idx = _qmm_parts(x, self._fused_qkvi)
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
    // mlx's softmax_single_row (kernels/softmax.h), on its bits: fast::exp of x - max, each lane sums its 4
    // values from 0, the lanes are added (K <= 8: two lanes hold values, so that sum has one order), and every
    // value is multiplied by the reciprocal of the sum. Until 2026-12-05 this summed the K values in one chain
    // and divided: 47% of the weights differed from stock in the last bit (1.6 M rows of random logits).
    float m = sel[0];
    for (int j = 1; j < K; ++j) m = metal::max(m, sel[j]);
    float e[K];
    float part[2] = {0.0f, 0.0f};
    for (int j = 0; j < K; ++j) {
      e[j] = metal::fast::exp(sel[j] - m);
      part[j / 4] = part[j / 4] + e[j];
    }
    const float inv = 1 / (part[0] + part[1]);
    for (int j = 0; j < K; ++j) { inds[row * K + j] = selid[j]; w[row * K + j] = e[j] * inv; }
  }
"""
_route_kernels = {}


def moe_route(logits, K):
    """logits [..., E] float32 -> (inds [..., K] uint32, w [..., K] float32), w = softmax over the K picked logits.
    The picks come out by rank (descending logit, ties by lower index), which is the order of
    mx.argpartition(-logits, K - 1)[..., :K] on this mlx, and the weights are mx.softmax's bits."""
    E = logits.shape[-1]
    key = (E, K)
    if key not in _route_kernels:
        assert E <= 1024 and K <= 8, "the softmax mirrors mlx's for up to 8 picks (two lanes of 4)"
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
        g, u = _qmm_parts(x, se._fused_gu)
        return se.down_proj(nn.silu(g) * u)
    return se(x)


_orig_switch_call = MOE.SwitchGLU.__call__


def _switch_call(self, x, indices):
    if not hasattr(self, "_fused_gu"):
        return _orig_switch_call(self, x, indices)
    if FLAGS.get("X") and _x_ok(self, x, indices):
        return _x_call(self, x, indices)
    if FLAGS.get("Y") and PF.y_ok(self, x, indices):
        return PF.y_call(self, x, indices)  # a prompt chunk: the experts as two direct block-multiply kernels
    if FLAGS.get("Z") and PF.z_ok(self, x, indices):
        return PF.z_call(self, x, indices)  # a prompt chunk: mlx's own gather kernel on bigger tiles (same bits)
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


# ------------------------------------------------------------------------------------------------ stage X
# The experts' two matmuls as direct kernels, decode only (one token, or up to VMAX tokens in verify mode):
#   XGU   gate|up of every (token, expert) pair + SwiGLU, on the fused 4-bit weights  (gather_qmm + compiled swiglu)
#   XDN   the down projection of every pair                                            (gather_qmm)
# Both do mlx's qmv_fast sums in mlx's order (16 values per lane per 512-value block, scale * accum + sum * bias per
# row and block, simd_sum over 32 lanes), so the result is bitwise mlx's. What changes is everything around the
# sums: no gather indexing, no [K, 2H] intermediate written and read back, one kernel less per layer.
_X_HDR = """
constant constexpr int K = {K};      // experts per token
constant constexpr int D = {D};      // input size of the gate|up matmul = output size of the down matmul
constant constexpr int H = {H};      // expert hidden size
constant constexpr int GSU = {GSU};  // quantization group size, gate|up
constant constexpr int GSD = {GSD};  // quantization group size, down
constant constexpr int RH = {RH};    // hidden units per simdgroup in XGU (it reads 2 * RH weight rows)
constant constexpr int RD = {RD};    // output rows per simdgroup in XDN
"""
_X_LOADX = r"""
    float xt[16];
    float sum = 0.0f;
    for (int i = 0; i < 16; i += 4) {
      const float x0 = static_cast<float>(x[xo + i]), x1 = static_cast<float>(x[xo + i + 1]),
                  x2 = static_cast<float>(x[xo + i + 2]), x3 = static_cast<float>(x[xo + i + 3]);
      sum += x0 + x1 + x2 + x3;
      xt[i] = x0; xt[i + 1] = x1 / 16.0f; xt[i + 2] = x2 / 256.0f; xt[i + 3] = x3 / 4096.0f;
    }
"""
_X_QDOT = r"""
      float accum = 0.0f;
      for (int i = 0; i < 4; i++) {
        accum += (xt[4 * i] * (ws[i] & 0x000f) + xt[4 * i + 1] * (ws[i] & 0x00f0) +
                  xt[4 * i + 2] * (ws[i] & 0x0f00) + xt[4 * i + 3] * (ws[i] & 0xf000));
      }
"""
_XGU_SRC = r"""
  const uint lane = thread_position_in_threadgroup.x;
  const uint rg = thread_position_in_grid.y;
  const uint k = thread_position_in_grid.z;   // (token, expert) pair
  const uint e = idx[k];
  const uint xrow = (k / K) * D;
  const uint row0 = e * (2 * H) + rg * RH;    // gate rows row0.., up rows H further
  float res[2 * RH];
  for (int r = 0; r < 2 * RH; ++r) res[r] = 0.0f;
  for (int b = 0; b < D / 512; ++b) {
    const uint xo = xrow + b * 512 + lane * 16;
""" + _X_LOADX + r"""
    const uint g = (b * 512 + lane * 16) / GSU;
    for (int r = 0; r < 2 * RH; ++r) {
      const uint row = row0 + (r < RH ? r : H + r - RH);
      const device uint16_t* ws = (const device uint16_t*)(w + row * (D / 8) + b * 64 + lane * 2);
""" + _X_QDOT + r"""
      res[r] += static_cast<float>(sc[row * (D / GSU) + g]) * accum + sum * static_cast<float>(bi[row * (D / GSU) + g]);
    }
  }
  for (int r = 0; r < 2 * RH; ++r) res[r] = simd_sum(res[r]);
  if (lane == 0) {
    for (int r = 0; r < RH; ++r) {   // nn.silu(gate) * up, every bf16 op rounded once as mlx's are
      const bfloat16_t gb = static_cast<bfloat16_t>(res[r]);
      const bfloat16_t ub = static_cast<bfloat16_t>(res[RH + r]);
      const float sg = static_cast<float>(SigmoidOp{}(gb));
      const float si = static_cast<float>(static_cast<bfloat16_t>(static_cast<float>(gb) * sg));
      out[k * H + rg * RH + r] = static_cast<bfloat16_t>(si * static_cast<float>(ub));
    }
  }
"""
_XDN_SRC = r"""
  const uint lane = thread_position_in_threadgroup.x;
  const uint rg = thread_position_in_grid.y;
  const uint k = thread_position_in_grid.z;
  const uint e = idx[k];
  const uint row0 = e * D + rg * RD;
  float res[RD];
  for (int r = 0; r < RD; ++r) res[r] = 0.0f;
  for (int b = 0; b < H / 512; ++b) {
    const uint xo = k * H + b * 512 + lane * 16;
""" + _X_LOADX + r"""
    const uint g = (b * 512 + lane * 16) / GSD;
    for (int r = 0; r < RD; ++r) {
      const uint row = row0 + r;
      const device uint16_t* ws = (const device uint16_t*)(w + row * (H / 8) + b * 64 + lane * 2);
""" + _X_QDOT + r"""
      res[r] += static_cast<float>(sc[row * (H / GSD) + g]) * accum + sum * static_cast<float>(bi[row * (H / GSD) + g]);
    }
  }
  for (int r = 0; r < RD; ++r) {
    const float s = simd_sum(res[r]);
    if (lane == 0) out[k * D + rg * RD + r] = static_cast<bfloat16_t>(s);
  }
"""
X_RH, X_RD = 2, 4  # rows per simdgroup (XGU reads 2 * X_RH weight rows); mlx's qmv_fast uses 4
_x_kernels = {}


def _x_static(sw):
    ok = getattr(sw, "_x_ok", None)
    if ok is None:
        f, d = getattr(sw, "_fused_gu", None), sw.down_proj
        if f is None:
            return False  # not fused (yet): do not cache, patch() may still fuse this module
        ok = False
        if isinstance(d, MOE.QuantizedSwitchLinear) and "bias" not in d:
            D, H = f["w"].shape[2] * 8, d.weight.shape[2] * 8
            ok = bool(f["bits"] == 4 and d.bits == 4 and f["mode"] == "affine" and d.mode == "affine"
                      and f["b"] is not None and f["s"].dtype == mx.bfloat16 and d.scales.dtype == mx.bfloat16
                      and f["w"].shape[1] == 2 * H and d.weight.shape[1] == D and D % 512 == 0 and H % 512 == 0
                      and f["gs"] % 16 == 0 and d.group_size % 16 == 0)
        sw._x_ok = ok
    return ok


def _x_ok(sw, x, indices):
    S = x.shape[1] if x.ndim == 3 else 0
    return (_x_static(sw) and x.ndim == 3 and x.shape[0] == 1 and x.dtype == mx.bfloat16 and indices.ndim == 3
            and (S == 1 or bool(FLAGS.get("V") and S <= VMAX)))


def _x_kernel(which, K, D, H, gsu, gsd):
    key = (which, K, D, H, gsu, gsd, X_RH, X_RD)
    if key not in _x_kernels:
        hdr = _kernel_a_text()[0] + _X_HDR.format(K=K, D=D, H=H, GSU=gsu, GSD=gsd, RH=X_RH, RD=X_RD)
        _x_kernels[key] = mx.fast.metal_kernel(
            name=f"qwen4_expert_{which}_{K}_{D}_{H}_{gsu}_{gsd}_{X_RH}_{X_RD}", input_names=["x", "w", "sc", "bi", "idx"],
            output_names=["out"], source=_XGU_SRC if which == "gu" else _XDN_SRC, header=hdr)
    return _x_kernels[key]


def _x_call(sw, x, indices):
    """x [1, S, D] bf16, indices [1, S, K] -> the K experts' outputs [1, S, K, D], bitwise SwitchGLU's."""
    f, d = sw._fused_gu, sw.down_proj
    S, K = indices.shape[1], indices.shape[2]
    D, H = x.shape[-1], d.weight.shape[2] * 8
    idx = mx.stop_gradient(indices).reshape(-1).astype(mx.uint32)
    return _x_dn(sw, _x_gu(sw, x, idx, S, K), idx, S, K)


def _x_gu(sw, x, idx, S, K):
    """SwiGLU(gate|up) of every (token, pick) pair: [S * K, H]. idx is the flat uint32 expert index."""
    f, d = sw._fused_gu, sw.down_proj
    D, H = x.shape[-1], d.weight.shape[2] * 8
    (act,) = _x_kernel("gu", K, D, H, f["gs"], d.group_size)(
        inputs=[x.reshape(-1), f["w"], f["s"], f["b"], idx], grid=(32, H // X_RH, S * K), threadgroup=(32, 1, 1),
        output_shapes=[(S * K, H)], output_dtypes=[x.dtype])
    return act


def _x_dn(sw, act, idx, S, K):
    f, d = sw._fused_gu, sw.down_proj
    D, H = d.weight.shape[1], d.weight.shape[2] * 8
    (ye,) = _x_kernel("dn", K, D, H, f["gs"], d.group_size)(
        inputs=[act, d.weight, d.scales, d.biases, idx], grid=(32, D // X_RD, S * K), threadgroup=(32, 1, 1),
        output_shapes=[(1, S, K, D)], output_dtypes=[act.dtype])
    return ye


# ------------------------------------------------------------------------------------------------ stages S, D
# The rest of the MoE block, for one decode token (S = 1):
#   stage S  SGU: the shared expert's gate|up + SwiGLU and the shared-gate logit in one kernel
#            (stock: 2 quantized matmuls, the silu kernel and a multiply)
#   stage D  XDC: the K experts' down projections, the shared expert's down projection, the routing-weighted sum,
#            the gated shared term and the inject into the HC streams in one kernel
#            (stage X + B: XDN, 1 quantized matmul, the combine kernel)
# With both, the block after the router is XGU, SGU, XDC: 3 kernels where stage X + B has 8.
# The 8-bit sums are mlx's qmv_fast order (8 values per lane per 256-value block, scale * accum + sum * bias per
# row and block, simd_sum over 32 lanes). That is what mx.quantized_matmul runs for ONE input vector at these
# shapes (probed 2026-12-05, mlx 0.32.5: 0 elements differ at S = 1; with 2 or more input vectors mlx picks
# other kernels and the last bits differ). The combine is stage B's math. So both stages are bitwise at S = 1,
# and verify mode (S > 1) keeps stage X + B.
_S_HDR = """
constant constexpr int HS = {HS};    // shared expert hidden size
constant constexpr int GSS = {GSS};  // quantization group size, shared gate|up
constant constexpr int GSO = {GSO};  // quantization group size, shared down
constant constexpr int GSL = {GSL};  // quantization group size, shared-gate logit
constant constexpr int RS = {RS};    // hidden units per simdgroup in SGU (it reads 2 * RS weight rows)
constant constexpr int HC = {HC};    // hyper streams
"""
_SGU_SRC = r"""
  const uint lane = thread_position_in_threadgroup.x;
  const uint rg = thread_position_in_grid.y;
  const uint r = thread_position_in_grid.z;   // token
  const bool logit = rg == HS / RS;           // the last simdgroup: the shared-gate logit (one weight row)
  const uint row0 = rg * RS;                  // gate rows row0.., up rows HS further
  float res[2 * RS];
  for (int q = 0; q < 2 * RS; ++q) res[q] = 0.0f;
  for (int b = 0; b < D / 256; ++b) {
    const uint off = b * 256 + lane * 8;
    float xt[8];
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) { xt[i] = static_cast<float>(x[r * D + off + i]); sum += xt[i]; }
    if (logit) {
      const device uint8_t* ws = (const device uint8_t*)gw + off;
      float accum = 0.0f;
      for (int i = 0; i < 8; ++i) accum += xt[i] * ws[i];
      res[0] += static_cast<float>(gsc[off / GSL]) * accum + sum * static_cast<float>(gbi[off / GSL]);
    } else {
      for (int q = 0; q < 2 * RS; ++q) {
        const uint row = row0 + (q < RS ? q : HS + q - RS);
        const device uint8_t* ws = (const device uint8_t*)w + row * D + off;
        float accum = 0.0f;
        for (int i = 0; i < 8; ++i) accum += xt[i] * ws[i];
        res[q] += static_cast<float>(sc[row * (D / GSS) + off / GSS]) * accum + sum * static_cast<float>(bi[row * (D / GSS) + off / GSS]);
      }
    }
  }
  for (int q = 0; q < 2 * RS; ++q) res[q] = simd_sum(res[q]);
  if (lane == 0) {
    if (logit) {
      glogit[r] = static_cast<bfloat16_t>(res[0]);
    } else {
      for (int q = 0; q < RS; ++q) {   // nn.silu(gate) * up, every bf16 op rounded once as mlx's are
        const bfloat16_t gb = static_cast<bfloat16_t>(res[q]);
        const bfloat16_t ub = static_cast<bfloat16_t>(res[RS + q]);
        const float sg = static_cast<float>(SigmoidOp{}(gb));
        const float si = static_cast<float>(static_cast<bfloat16_t>(static_cast<float>(gb) * sg));
        act[r * HS + row0 + q] = static_cast<bfloat16_t>(si * static_cast<float>(ub));
      }
    }
  }
"""
_XDC_SRC = r"""
  // Threadgroup = K + 1 simdgroups of 32 lanes: simdgroup j < K is pick j's expert, simdgroup K the shared expert.
  // Each computes RD rows of its down projection; simdgroup 0 then combines them and writes the HC streams.
  const uint lane = thread_position_in_threadgroup.x;
  const uint j = thread_position_in_threadgroup.y;
  const uint rg = threadgroup_position_in_grid.y;
  const uint r = thread_position_in_grid.z;   // token
  threadgroup float part[(K + 1) * RD];
  float res[RD];
  for (int q = 0; q < RD; ++q) res[q] = 0.0f;
  if (j < K) {
    const uint k = r * K + j;
    const uint row0 = idx[k] * D + rg * RD;
    for (int b = 0; b < H / 512; ++b) {
      const uint xo = k * H + b * 512 + lane * 16;
""" + _X_LOADX + r"""
      const uint g = (b * 512 + lane * 16) / GSD;
      for (int q = 0; q < RD; ++q) {
        const uint row = row0 + q;
        const device uint16_t* ws = (const device uint16_t*)(w + row * (H / 8) + b * 64 + lane * 2);
""" + _X_QDOT + r"""
        res[q] += static_cast<float>(sc[row * (H / GSD) + g]) * accum + sum * static_cast<float>(bi[row * (H / GSD) + g]);
      }
    }
  } else {
    for (int b = 0; b < HS / 256; ++b) {
      const uint off = b * 256 + lane * 8;
      float xt[8];
      float sum = 0.0f;
      for (int i = 0; i < 8; ++i) { xt[i] = static_cast<float>(sx[r * HS + off + i]); sum += xt[i]; }
      for (int q = 0; q < RD; ++q) {
        const uint row = rg * RD + q;
        const device uint8_t* ws = (const device uint8_t*)sw + row * HS + off;
        float accum = 0.0f;
        for (int i = 0; i < 8; ++i) accum += xt[i] * ws[i];
        res[q] += static_cast<float>(ssc[row * (HS / GSO) + off / GSO]) * accum + sum * static_cast<float>(sbi[row * (HS / GSO) + off / GSO]);
      }
    }
  }
  for (int q = 0; q < RD; ++q) {
    const float s = simd_sum(res[q]);
    if (lane == 0) part[j * RD + q] = static_cast<float>(static_cast<bfloat16_t>(s));   // each matmul output is bf16
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (j == 0 && lane < RD) {   // stage B's combine + inject, for output element d
    const uint d = rg * RD + lane;
    float acc = 0.0f;
    for (int p = 0; p < K; ++p) {   // two statements, as in stage B's kernel: no fused multiply-add
      const float pr = part[p * RD + lane] * rw[r * K + p];
      acc = acc + pr;
    }
    const float o = static_cast<float>(static_cast<bfloat16_t>(acc));
    const float sgm = static_cast<float>(SigmoidOp{}(gl[r]));
    const float sp = static_cast<float>(static_cast<bfloat16_t>(sgm * part[K * RD + lane]));
    const float moe = static_cast<float>(static_cast<bfloat16_t>(o + sp));
    for (int t = 0; t < HC; ++t) {
      const float pj = static_cast<float>(static_cast<bfloat16_t>(moe * static_cast<float>(inj[r * HC + t])));
      h_out[(r * HC + t) * D + d] = static_cast<bfloat16_t>(static_cast<float>(h[(r * HC + t) * D + d]) + pj);
    }
  }
"""
S_RS = 2  # hidden units per simdgroup in SGU
_s_kernels = {}


def _s_static(moe):
    """Can stages S and D run on this SparseMoeBlock? (8-bit affine shared expert and shared gate, bf16 scales.)"""
    ok = getattr(moe, "_s_ok", None)
    if ok is None:
        se, sg = moe.shared_expert, moe.shared_expert_gate
        sf, sd = getattr(se, "_fused_gu", None), se.down_proj
        if sf is None:
            return False  # not fused (yet): do not cache, patch() may still fuse this module
        ok = False
        if (sf["b"] is not None and isinstance(sd, nn.QuantizedLinear)
                and isinstance(sg, nn.QuantizedLinear) and "bias" not in sd and "bias" not in sg):
            D, HS = sf["w"].shape[1] * 4, sd.weight.shape[1] * 4
            ok = bool(sf["bits"] == 8 and sf["mode"] == "affine" and (sd.bits, sd.mode) == (8, "affine")
                      and (sg.bits, sg.mode) == (8, "affine")
                      and all(a.dtype == mx.bfloat16 for a in (sf["s"], sd.scales, sg.scales))
                      and sf["w"].shape[0] == 2 * HS and sd.weight.shape[0] == D
                      and tuple(sg.weight.shape) == (1, D // 4) and D % 256 == 0 and HS % 256 == 0
                      and all(g % 8 == 0 for g in (sf["gs"], sd.group_size, sg.group_size)))
        moe._s_ok = ok
    return ok


def _s_kernel(which, moe, K, D, HC):
    sw, se, sg = moe.switch_mlp, moe.shared_expert, moe.shared_expert_gate
    f, d, sf, sd = sw._fused_gu, sw.down_proj, se._fused_gu, se.down_proj
    H, HS = d.weight.shape[2] * 8, sd.weight.shape[1] * 4
    key = (which, K, D, H, f["gs"], d.group_size, HS, sf["gs"], sd.group_size, sg.group_size, HC, X_RD, S_RS)
    if key not in _s_kernels:
        hdr = (_kernel_a_text()[0] + _X_HDR.format(K=K, D=D, H=H, GSU=f["gs"], GSD=d.group_size, RH=X_RH, RD=X_RD)
               + _S_HDR.format(HS=HS, GSS=sf["gs"], GSO=sd.group_size, GSL=sg.group_size, RS=S_RS, HC=HC))
        name = "qwen4_moe_" + "_".join(str(v) for v in key)
        if which == "sgu":
            _s_kernels[key] = mx.fast.metal_kernel(
                name=name, input_names=["x", "w", "sc", "bi", "gw", "gsc", "gbi"], output_names=["act", "glogit"],
                source=_SGU_SRC, header=hdr)
        else:
            _s_kernels[key] = mx.fast.metal_kernel(
                name=name, input_names=["x", "w", "sc", "bi", "idx", "rw", "sx", "sw", "ssc", "sbi", "gl", "h", "inj"],
                output_names=["h_out"], source=_XDC_SRC, header=hdr)
    return _s_kernels[key]


def _moe_inject(moe, x, h, inject):
    """h + inject * SparseMoeBlock(x) on the hyper state: x [1, S, D], h [1, S, HC * D], inject [1, S, HC], all
    bf16 -> [1, S, HC * D]. Stage B's kernel, or stages S / D where they apply (one token, stage X on)."""
    S, D, HC = x.shape[1], x.shape[-1], inject.shape[-1]
    sw, se = moe.switch_mlp, moe.shared_expert
    idx, w = _route(moe, x)
    K = idx.shape[-1]
    fast = S == 1 and bool(FLAGS.get("X")) and _x_ok(sw, x, idx) and _s_static(moe)
    use_s, use_d = fast and bool(FLAGS.get("S")), fast and bool(FLAGS.get("D"))
    if not (use_s or use_d):
        ye, g, sh = sw(x, idx), moe.shared_expert_gate(x), _shared(se, x)
        (h_out,) = _combine_kernel(K, D, HC)(
            inputs=[ye.reshape(-1), w.reshape(-1).astype(mx.float32), g.reshape(-1).astype(mx.bfloat16),
                    sh.reshape(-1), h.reshape(-1), inject.reshape(-1).astype(mx.bfloat16)],
            grid=(D, S, 1), threadgroup=(min(D, 256), 1, 1), output_shapes=[(1, S, HC * D)], output_dtypes=[h.dtype])
        return h_out
    sf, sd, sg = se._fused_gu, se.down_proj, moe.shared_expert_gate
    HS = sd.weight.shape[1] * 4
    fidx = mx.stop_gradient(idx).reshape(-1).astype(mx.uint32)
    act = _x_gu(sw, x, fidx, S, K)
    if use_s:
        sact, gl = _s_kernel("sgu", moe, K, D, HC)(
            inputs=[x.reshape(-1), sf["w"], sf["s"], sf["b"], sg.weight, sg.scales, sg.biases],
            grid=(32, HS // S_RS + 1, S), threadgroup=(32, 1, 1), output_shapes=[(S, HS), (S,)],
            output_dtypes=[x.dtype, x.dtype])
    else:
        gt, up = _qmm_parts(x, sf)
        sact, gl = nn.silu(gt) * up, sg(x)
    rw, inj = w.reshape(-1).astype(mx.float32), inject.reshape(-1).astype(mx.bfloat16)
    if use_d:
        d = sw.down_proj
        (h_out,) = _s_kernel("xdc", moe, K, D, HC)(
            inputs=[act, d.weight, d.scales, d.biases, fidx, rw, sact.reshape(-1), sd.weight, sd.scales, sd.biases,
                    gl.reshape(-1).astype(mx.bfloat16), h.reshape(-1), inj],
            grid=(32, (K + 1) * (D // X_RD), S), threadgroup=(32, K + 1, 1), output_shapes=[(1, S, HC * D)],
            output_dtypes=[h.dtype])
        return h_out
    ye, sh = _x_dn(sw, act, fidx, S, K), sd(sact)
    (h_out,) = _combine_kernel(K, D, HC)(
        inputs=[ye.reshape(-1), rw, gl.reshape(-1).astype(mx.bfloat16), sh.reshape(-1), h.reshape(-1), inj],
        grid=(D, S, 1), threadgroup=(min(D, 256), 1, 1), output_shapes=[(1, S, HC * D)], output_dtypes=[h.dtype])
    return h_out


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
  for (int j = 0; j < K; ++j) {
    // Product and sum in two statements: written as one, the compiler fuses them into a multiply-add, and
    // about 3 outputs in a million then differ from mlx's separate multiply and sum by one bf16 step
    // (251 of 86.5 million on random inputs, 0 with the split; measured 2026-12-05).
    const float p = static_cast<float>(ye[(r * K + j) * D + d]) * w[r * K + j];
    acc = acc + p;
  }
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
    logit [.., 1], shared expert output [.., D]). Used by the real-weight checks and the profile."""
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
    # Stage K: a prompt chunk through stage B's combine kernel (it takes any number of token rows).
    chunk = bool(FLAGS.get("K")) and B == 1 and S > VMAX and h.dtype == mx.bfloat16
    if not ((FLAGS.get("B") and B == 1 and (S == 1 or verify) and h.dtype == mx.bfloat16) or chunk):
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
    return _moe_inject(self.mlp, x, h, inject)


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
# Tried and removed (2026-12-05, results/ab_n_512*.json): the same math in a wide layout with no threadgroup
# barrier (KD: one simdgroup of 32 lanes over a stream's D inputs for a few down rows, simd_sum instead of the
# shared-memory reduction; KU: one simdgroup per few output elements, its lanes splitting the R low-rank inputs).
# On real decode at 512 tokens it lost in every setting: 55.5 -> 46.1 tok/s as first written, 50.2 at its best
# setting, 53.2 with only the up kernel replaced.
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
    key = (D, HC, R, rows, self.hc_norm.eps, rpt)
    if key not in _mixer_kernels:
        hdr_ops, _ = _kernel_a_text()
        hdr = hdr_ops + "".join(f"constant constexpr int {k} = {v};\n" for k, v in
                                {"D": D, "HC": HC, "R": R, "GPS": D // 64, "ROWS": rows, "RPT": rpt}.items())
        hdr += f"constant constexpr float EPS = {_f32(self.hc_norm.eps)};\n"
        _mixer_kernels[key] = (
            mx.fast.metal_kernel(name=f"qwen4_hc_down_{D}_{HC}_{R}_{rows}_{rpt}", input_names=["h", "nw", "wq", "sc", "bi"],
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
    if not (hyper.dtype == mx.bfloat16 and len(lead) == 2 and lead[0] == 1
            and ((FLAGS.get("G") and (S == 1 or (FLAGS.get("V") and S <= VMAX)))
                 or (FLAGS.get("K") and S > VMAX))):  # stage K: stage G's kernel on a prompt chunk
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


# ------------------------------------------------------------------------------------------------ stage H
# Stage P's n-gram kernels for a prompt chunk (any number of tokens, with or without a cache). The stock lookup
# is 159 ms of a 2.5 s forward at 2048 tokens (probes/prefill_budget.py, 2026-12-05): int64 hash ops and, per
# head, three gathers and a dequantize. The kernels give the same bits (selftest_h at load, check_ple_real.py).
_orig_embed_call = L.NGramEmbedding.__call__


def _embed_ok(emb, ids, cache):
    return (ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] >= 1 and not emb.training
            and (cache is None or getattr(cache, "lengths", None) is None) and _ple_embed_ok(emb))


def _embed_call(self, ids, cache=None):
    if not (FLAGS.get("H") and _embed_ok(self, ids, cache)):
        return _orig_embed_call(self, ids, cache)
    n, eos = self.ngram_size, self.eos_token_id
    prev = cache[3] ^ eos if (cache is not None and cache[3] is not None) else mx.full((1, n - 1), eos, ids.dtype)
    history = mx.concatenate([prev, ids], axis=1)
    if cache is not None:
        cache[3] = L._keep_last(history, n=n - 1, lengths=None) ^ eos
    return _ple_embed(self, history.astype(mx.int32), ids.shape[1])


def selftest_h(model, tokens=(1, 3, 300)):
    """Stage H against the stock lookup on every PLE layer's real tables: random ids with EOS runs in them, from
    an empty history, bitwise. Returns (ok, reason)."""
    embs = [l.ple.ple_embedding for l in model.layers if getattr(l, "ple", None) is not None]
    if not embs:
        return False, "the model has no PLE layer"
    try:
        for emb in embs:
            if not _ple_embed_ok(emb):
                return False, "n-gram tables are not 4-bit affine, group 32, bf16 scales"
            args = getattr(model, "args", None)
            vocab = int(getattr(getattr(args, "text", args), "vocab_size", 0) or 1000)
            for S in tokens:
                mx.random.seed(11 + S)
                ids = mx.random.randint(0, vocab, (1, S)).astype(mx.int32)
                ids = mx.where(mx.random.uniform(shape=(1, S)) < 0.08, emb.eos_token_id, ids)
                ref = _orig_embed_call(emb, ids, None)
                n, eos = emb.ngram_size, emb.eos_token_id
                hist = mx.concatenate([mx.full((1, n - 1), eos, ids.dtype), ids], axis=1)
                got = _ple_embed(emb, hist.astype(mx.int32), S)
                mx.eval(ref, got)
                if ref.shape != got.shape or ref.dtype != got.dtype or not mx.array_equal(
                        ref.view(mx.uint16), got.view(mx.uint16)).item():
                    return False, f"not bitwise equal to the stock n-gram lookup at {S} tokens"
    except Exception as e:  # a kernel that does not build on this mlx: stay stock
        return False, f"{type(e).__name__}: {e}"
    return True, None


def set_profile(name):
    """Switch a patched model between its two profiles (the stages patch() left off stay off):
      "exact"  only the stages whose output is unpatched mlx-lm's bits. Checked at load (the stages' self-tests)
               and on the whole model by exact_audit.py: prompt forwards, decode steps and chunks of 2 to 513
               tokens, logits and every cache state bitwise.
      "fast"   the float stages too (M, E in decode, Y in prefill: sums in another order than mlx's kernels), and
               stage F fused at every row count (the small projections then take another of mlx's kernels)."""
    assert name in ("exact", "fast"), name
    fast = name == "fast"
    for k in ("M", "E", "Y"):
        FLAGS[k] = fast and bool(_PATCHED.get(k))
    FLAGS["F_FUSE_ALL"] = fast
    return name


_PATCHED = {}


def selftest_f(model, rows=(1, 2, 3, 13, 14, 16, 17, 32, 33, 64, 65, 129, 384, 385, 512, 513, 1100)):
    """Stage F against unpatched mlx-lm's bits: for the fused dense weights of the first layer of each kind, the
    member outputs of _qmm_both() against the stock op on each member's slice of the bytes, bitwise, at row counts
    on both sides of each route change of mlx's. Inputs in float32 (another sum order then shows in most
    elements; in bf16 only in a few per 10,000) and in bf16. -> (ok, reason)."""
    sites = []
    for l in model.layers:
        if l.layer_type == "linear_attention" and not any(n == "gdn in-proj" for n, _ in sites):
            sites.append(("gdn in-proj", l.linear_attn._fused_in))
        if l.layer_type != "linear_attention" and not any(n == "attention in-proj" for n, _ in sites):
            sites.append(("attention in-proj", l.self_attn._fused_qkvi))
        if not any(n == "shared gate|up" for n, _ in sites):
            sites.append(("shared gate|up", l.mlp.shared_expert._fused_gu))
    was = FLAGS.get("Q")
    FLAGS["Q"] = False  # the fused op itself; stage Q has its own self-test against it
    try:
        for name, f in sites:
            if "edges" not in f or f["mode"] != "affine":
                continue
            e, K = f["edges"], f["w"].shape[1] * 32 // f["bits"]
            kw = dict(transpose=True, group_size=f["gs"], bits=f["bits"], mode=f["mode"])
            for M in rows:
                for dt in (mx.float32, mx.bfloat16):
                    mx.random.seed(7 * M + int(dt == mx.bfloat16))
                    x = mx.random.normal((1, M, K)).astype(dt)
                    parts = _qmm_parts(x, f)
                    ref = [mx.quantized_matmul(x, f["w"][lo:hi], f["s"][lo:hi], f["b"][lo:hi], **kw)
                           for lo, hi in zip(e[:-1], e[1:])]
                    mx.eval(parts, ref)
                    view = mx.uint32 if dt == mx.float32 else mx.uint16
                    for i, (a, b) in enumerate(zip(parts, ref)):
                        if a.shape != b.shape or a.dtype != b.dtype or not mx.array_equal(a.view(view), b.view(view)).item():
                            return False, f"{name}, member {i}, {M} rows, {'float32' if dt == mx.float32 else 'bf16'} input"
    except Exception as ex:  # noqa: BLE001
        return False, f"{type(ex).__name__}: {str(ex).splitlines()[-1][:200]}"
    finally:
        FLAGS["Q"] = was
    return True, None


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


def patch(model, F=True, R=True, C=True, A=False, B=False, G=False, I=False, M=False, P=False, E=False, X=False,
          S=False, D=False, Y=False, Q=False, H=False, T=False, K=False, U=False, Z=False):
    done = {"F": 0, "R": R, "C": C, "A": A and F, "B": B, "G": G, "I": I and F, "M": M, "P": P, "E": E,
            "X": X and F, "S": S and X and B and F, "D": D and X and B and F}
    FLAGS["X"] = X and F  # the expert kernels read the fused gate|up weights
    FLAGS["Y"] = FLAGS["Q"] = FLAGS["H"] = FLAGS["T"] = FLAGS["U"] = FLAGS["Z"] = False  # prefill stages: on below, after self-tests
    L.NGramEmbedding.__call__ = _embed_call
    FLAGS["S"] = done["S"]  # stages S and D ride on stage B's layer call and stage X's gate|up kernel
    FLAGS["D"] = done["D"]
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
    FLAGS["F_SAFE"] = 0
    if F:
        for layer in model.layers:
            done["F"] += fuse_layer(layer)
        # Fused or member by member, by mlx's own choice of kernel per row count: checked against the members
        # here. If it does not hold on this mlx or GPU, stop fusing forwards of 2 rows or more (then of any).
        for level in (0, 1, 2):
            FLAGS["F_SAFE"] = level
            for m in model.modules():
                for k in ("_fused_in", "_fused_qkvi", "_fused_gu"):
                    f = getattr(m, k, None)
                    if isinstance(f, dict) and "bad" in f:
                        f["bad"].clear()
            ok, why = selftest_f(model)
            if ok:
                break
            print(f"qwen4_kernels: stage F is not bitwise the unfused projections ({why}); "
                  + ("the fused weights now run member by member for 2 rows or more" if level == 0 else
                     "the fused weights now run member by member" if level == 1 else
                     "and still is not member by member: the outputs are NOT the unpatched model's bits"), flush=True)
        done["F_exact"] = bool(ok)
        done["F_member_by_member"] = FLAGS["F_SAFE"]
    _GR_FALLBACK[0] = _compile_gated_residual() if C else _orig_gr_call
    L.GatedResidual.__call__ = _gr_call
    if C:
        L._inject = _inject_c
    if (Y or Q) and F:
        # Stage Y is built on Metal source the installed mlx ships as headers, and stage Q is bitwise only where
        # neither of mlx's matmuls splits its sum (rules read from mlx's source): run each once against the stock
        # op on the real weights, and leave it off (loudly) if it does not build or does not agree.
        st = PF.selftest(model, _switch_call, _q_sites(model) if Q else ())
        for k, want in (("Y", Y), ("Q", Q)):
            FLAGS[k] = done[k] = bool(want and st.get(k))
            if want and not st.get(k):
                print(f"qwen4_kernels: prefill stage {k} left OFF: {st.get(k + '_reason')}", flush=True)
    else:
        done["Y"] = done["Q"] = False
    done["H"] = False
    if H:
        ok, why = selftest_h(model)
        FLAGS["H"] = done["H"] = ok
        if not ok:
            print(f"qwen4_kernels: prefill stage H left OFF: {why}", flush=True)
    FLAGS["K"] = done["K"] = bool(K)
    done["T"] = False
    if T:
        gdn = next((l.linear_attn for l in model.layers if l.layer_type == "linear_attention"), None)
        ok, why = ((False, "the model has no Gated DeltaNet layer") if gdn is None else
                   PF.selftest_t(gdn.n_k, gdn.n_v, gdn.dk, gdn.dv, gdn.conv1d.weight.dtype))
        FLAGS["T"] = done["T"] = ok
        if not ok:
            print(f"qwen4_kernels: prefill stage T left OFF: {why}", flush=True)
    done["U"] = False
    if U and F:
        ok, why = selftest_u(model)
        FLAGS["U"] = done["U"] = ok
        if not ok:
            print(f"qwen4_kernels: prefill stage U left OFF: {why}", flush=True)
    done["Z"] = False
    if Z and F:
        ok, why = selftest_z(model)
        FLAGS["Z"] = done["Z"] = ok
        if not ok:
            print(f"qwen4_kernels: prefill stage Z left OFF: {why}", flush=True)
    _PATCHED.clear()
    _PATCHED.update({k: bool(FLAGS.get(k)) for k in ("M", "E", "Y")})
    return done


def selftest_z(model, tokens=(1280, 1500), layers=2):
    """Stage Z against the stock sorted path (mx.gather_qmm) on the first layers' real expert weights: random
    inputs, picks skewed so that some experts fill whole tiles, bitwise, on data the kernel has not run on."""
    sws = [l.mlp.switch_mlp for l in model.layers][:layers]
    was = {k: FLAGS.get(k) for k in "XYZ"}
    try:
        for sw in sws:
            if not PF.z_static(sw):
                return False, "expert weights not eligible"
            f = sw._fused_gu
            E, D = f["w"].shape[0], f["w"].shape[2] * 32 // f["bits"]
            for S in tokens:
                for seed in (1, 2, 3):
                    mx.random.seed(1000 * S + seed)
                    x = mx.random.normal((1, S, D)).astype(mx.bfloat16)
                    idx = mx.where(mx.random.uniform(shape=(1, S, 8)) < 0.5, mx.random.randint(0, min(4, E), (1, S, 8)),
                                   mx.random.randint(0, E, (1, S, 8))).astype(mx.uint32)
                    FLAGS.update(X=False, Y=False, Z=False)
                    ref = _switch_call(sw, x, idx)
                    FLAGS["Z"] = True
                    if not PF.z_ok(sw, x, idx):
                        if S * 8 // E >= PF.Z_MIN_ROWS_PER_EXPERT:
                            return False, "call not eligible"
                        continue  # too few rows per expert for the stage: stock either way
                    got = _switch_call(sw, x, idx)
                    mx.eval(ref, got)
                    if seed > 1 and (ref.shape != got.shape or ref.dtype != got.dtype or not mx.array_equal(
                            ref.view(mx.uint16), got.view(mx.uint16)).item()):
                        return False, f"not bitwise equal to mx.gather_qmm at {S} tokens"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e).splitlines()[-1][:200]}"
    finally:
        FLAGS.update(was)
    return True, None


def selftest_u(model, tokens=(65, 150), layers=2):
    """Stage U against the stock ops on the first Gated DeltaNet layers' real weights: random input and a random
    cache, the layer's output and both new cache states bitwise, each on data the kernels have not run on."""
    from mlx_lm.models.cache import ArraysCache
    gdns = [l.linear_attn for l in model.layers if l.layer_type == "linear_attention"][:layers]
    if not gdns:
        return False, "the model has no Gated DeltaNet layer"
    was = FLAGS.get("U")
    try:
        for gdn in gdns:
            if not PF.u_static(gdn):
                return False, "Gated DeltaNet shapes or dtypes not eligible"
            D = gdn._fused_in["w"].shape[1] * 32 // gdn._fused_in["bits"]
            for S in tokens:
                for seed in (1, 2, 3):
                    mx.random.seed(100 * S + seed)
                    x = mx.random.normal((1, S, D)).astype(mx.bfloat16)
                    cst = mx.random.normal((1, gdn.conv_kernel_size - 1, gdn.conv_dim)).astype(mx.bfloat16)
                    st = mx.random.normal((1, gdn.n_v, gdn.dv, gdn.dk)) * 0.1
                    res = []
                    for on in (False, True):
                        FLAGS["U"] = on
                        c = ArraysCache(2)
                        c[0], c[1] = cst, st
                        if on and not _gdn_chunk_ok(gdn, x, None, c):
                            return False, "call not eligible"
                        y = _gdn_call(gdn, x, None, c)
                        mx.eval(y, c[0], c[1])
                        res.append((y, c[0], c[1]))
                    if seed == 1:
                        continue  # the first data set only dirties the buffers
                    for a, b, name in zip(res[0], res[1], ("output", "conv state", "recurrent state")):
                        va, vb = (a.view(mx.uint16), b.view(mx.uint16)) if a.dtype == mx.bfloat16 else (
                            a.view(mx.uint32), b.view(mx.uint32))
                        if a.shape != b.shape or a.dtype != b.dtype or not mx.array_equal(va, vb).item():
                            return False, f"{name} not bitwise equal to the stock ops at {S} tokens"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e).splitlines()[-1][:200]}"
    finally:
        FLAGS["U"] = was
    return True, None
