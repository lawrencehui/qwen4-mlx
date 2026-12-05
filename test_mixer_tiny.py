"""Stage M (the two-kernel GatedResidual) on a tiny random Qwen4 whose mixers are quantized as the real model's
(8-bit, group 64). Stage M is not bitwise (its float sums run in another order than mlx's kernels), so:

1. Unit: every GatedResidual of the model, stock call vs the fused call, on random hyper states, S = 1 and 3.
   Reported: share of elements that differ and the largest difference in units of the output's bf16 step.
   Pass: at most 2 bf16 steps anywhere, and under 3% of elements differ.
2. Mutations of the fused path (scales of the wrong quantization group; no norm weight; sum instead of mean)
   must each fail check 1 by a wide margin, so check 1 can see a wrong kernel.
3. End to end, teacher-forced (stock's greedy tokens fed to both, so one flipped near-tie cannot change the
   inputs): 40-token prompt + 24 steps, all stages + M vs stock. Pass: every logit within 5% of the logit scale.
   A last-bit difference in one mixer stays in the recurrent state, so later steps are close, not equal.
"""
import pathlib, sys

import mlx.core as mx
import mlx.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_port_tiny import run  # noqa: E402


def make(hidden=64, moe=32, expert_gs=None, shared8=False):
    from mlx_lm.models import qwen4_exp
    mx.random.seed(0)
    args = qwen4_exp.ModelArgs(model_type="qwen4_exp", text_config=dict(
        hidden_size=hidden, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        vocab_size=10_000, rms_norm_eps=1e-6, full_attention_interval=4, num_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=moe, shared_expert_intermediate_size=moe, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        hc_count=4, hc_lowrank=64, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8,
        indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=101, ple_embed_dim=128,
        ple_layer_ids=[2], eos_token_id=1, output_gate_type="sigmoid",
        rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25}))
    model = qwen4_exp.Model(args)

    def pred(path, m):
        if not hasattr(m, "to_quantized") or path.endswith("mlp.gate"):
            return False
        if path.endswith(("input_mix_weight_down", "input_mix_weight_up")):
            return {"group_size": 64, "bits": 8}
        if expert_gs and "switch_mlp" in path:
            return {"group_size": expert_gs, "bits": 4}
        if shared8 and path.endswith("shared_expert_gate"):  # as the real model: 8-bit, group 64
            return {"group_size": 64, "bits": 8}
        if shared8 and "shared_expert." in path:  # as the real model: 8-bit, group 128
            return {"group_size": 128, "bits": 8}
        return m.weight.shape[-1] % 32 == 0

    nn.quantize(model, 32, 4, class_predicate=pred)
    # Norm weights away from 1, so a kernel that drops them is seen.
    m = model.model
    for g in [g for l in m.layers for g in (l.attn_hyper_connection, l.mlp_hyper_connection)] + [m.hyper_connection_mixer]:
        g.hc_norm.weight = 1.0 + 0.5 * mx.random.normal(g.hc_norm.weight.shape)
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    return model


def forced(model, ids, toks):
    cache = model.make_cache()
    outs = [model(mx.array([ids]), cache=cache)[:, -1].astype(mx.float32)]
    for t in toks[:-1]:
        outs.append(model(mx.array([[t]]), cache=cache)[:, -1].astype(mx.float32))
    mx.eval(outs)
    return outs


def ulps(a, b):
    """Largest |a - b| in bf16 steps of the larger value (8 significant bits), and the share that differ."""
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    mag = mx.maximum(mx.abs(a), mx.abs(b))
    step = mx.power(2.0, mx.floor(mx.log2(mx.maximum(mag, 1e-30))) - 7)
    d = mx.abs(a - b)
    return float((d / step).max().item()), float((d > 0).astype(mx.float32).mean().item())


def unit(model, K, stock_call):
    worst, share, n = 0.0, 0.0, 0
    m = model.model
    grs = [g for l in m.layers for g in (l.attn_hyper_connection, l.mlp_hyper_connection)] + [m.hyper_connection_mixer]
    for i, g in enumerate(grs):
        assert K._mixer_ok(g), "tiny mixer not eligible for stage M"
        for S in (1, 3):
            mx.random.seed(100 + i * 7 + S)
            hyper = (mx.random.normal((1, S, g.hc * g.d)) * 3).astype(mx.bfloat16)
            ref, got = stock_call(g, hyper), K._mixer_call(g, hyper)
            ref, got = (ref, got) if isinstance(ref, tuple) else ((ref,), (got,))
            for r_, g_ in zip(ref, got):
                assert r_.shape == g_.shape, (r_.shape, g_.shape)
                u, s = ulps(r_, g_)
                worst, share, n = max(worst, u), share + s, n + 1
    return worst, share / n


def main():
    model = make()
    mx.random.seed(1)
    ids = [int(x) for x in mx.random.randint(2, 10_000, (40,)).tolist()]
    bp, bo, bt = run(model, ids)
    import qwen4_kernels as K
    stock_call = K._orig_gr_call
    ok = True

    w, s = unit(model, K, stock_call)
    print(f"1. fused vs stock GatedResidual: worst {w:.2f} bf16 steps, {100 * s:.2f}% of elements differ")
    ok &= w <= 2.0 and s < 0.03

    kd, ku = K._KD_SRC, K._KU_SRC
    muts = {"down scales of the next group": ("kd", "sc[g]", "sc[g + 1]"),
            "no norm weight in KD": ("kd", "n0 * static_cast<float>(nw[base + i])", "n0"),
            "sum instead of mean": ("ku", "acc / static_cast<float>(HC)", "acc"),
            "up bias dropped": ("ku", "+ static_cast<float>(bi[o * (R / 64) + g]) * ls[g]", "")}
    for name, (which, old, new) in muts.items():
        src = kd if which == "kd" else ku
        assert old in src, name
        K._KD_SRC, K._KU_SRC = (src.replace(old, new), ku) if which == "kd" else (kd, src.replace(old, new))
        K._mixer_kernels.clear()
        w, s = unit(model, K, stock_call)
        seen = w > 8.0
        print(f"2. mutation '{name}': worst {w:.1f} steps, {100 * s:.1f}% differ -> {'seen' if seen else 'MISSED'}")
        ok &= seen
    K._KD_SRC, K._KU_SRC = kd, ku
    K._mixer_kernels.clear()

    ref = forced(model, ids, bt)
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True))
    got = forced(model, ids, bt)
    scale = float(mx.abs(ref[0]).max().item())
    dd = [float(mx.abs(x - y).max().item()) for x, y in zip(ref, got)]
    print(f"3. end to end, teacher-forced: max|logit diff| {max(dd):.3g} (logit scale {scale:.3g}); "
          f"{sum(d == 0 for d in dd)}/{len(dd)} steps bitwise equal")
    ok &= max(dd) <= 5e-2 * scale
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
