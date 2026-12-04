"""qwen4_kernels on a tiny random quantized Qwen4 (mlx-lm's test config, 8 layers): stock vs patched logits for a
40-token prompt and 24 greedy decode steps. Random weights, so the check is numerical agreement, not text. The prompt
exceeds the indexer budget (8), so decode takes the sparse-attention path.

python test_port_tiny.py            runs each stage (F, R, C, FRC) in its own process and prints PASS/FAIL
python test_port_tiny.py F=1,R=0,C=0   one stage in this process
"""
import pathlib, subprocess, sys

import mlx.core as mx
import mlx.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def make():
    from mlx_lm.models import qwen4_exp
    mx.random.seed(0)
    args = qwen4_exp.ModelArgs(model_type="qwen4_exp", text_config=dict(
        hidden_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        vocab_size=10_000, rms_norm_eps=1e-6, full_attention_interval=4, num_experts=8, num_experts_per_tok=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=32, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        hc_count=4, hc_lowrank=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8,
        indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=101, ple_embed_dim=128,
        ple_layer_ids=[2], eos_token_id=1, output_gate_type="sigmoid",
        rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25}))
    model = qwen4_exp.Model(args)
    nn.quantize(model, 32, 4, class_predicate=lambda path, m: hasattr(m, "to_quantized")
                and not path.endswith("mlp.gate") and m.weight.shape[-1] % 32 == 0)
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    return model


def run(model, ids, n=24):
    cache = model.make_cache()
    logits = model(mx.array([ids]), cache=cache)
    prefill = logits.astype(mx.float32)
    outs = [prefill[:, -1]]
    toks = []
    for _ in range(n):
        t = int(mx.argmax(outs[-1], axis=-1).item())
        toks.append(t)
        outs.append(model(mx.array([[t]]), cache=cache)[:, -1].astype(mx.float32))
    mx.eval(outs, prefill)
    return prefill, outs, toks


def one(stage):
    kw = {k: bool(int(v)) for k, v in (p.split("=") for p in stage.split(","))}
    model = make()
    mx.random.seed(1)
    ids = [int(x) for x in mx.random.randint(2, 10_000, (40,)).tolist()]
    bp, bo, bt = run(model, ids)
    import qwen4_kernels
    print(stage, "->", qwen4_kernels.patch(model, **kw))
    import qwen4_kernels as K
    calls = {'n': 0}
    orig = K._gdn_kernel
    def counted(*a, **k):
        calls['n'] += 1
        return orig(*a, **k)
    K._gdn_kernel = counted
    pp, po, pt = run(model, ids)
    print(f"   kernel A calls: {calls['n']}")
    if kw.get('A') and calls['n'] == 0:
        print('   kernel A requested but never ran')
        return False
    scale = float(mx.abs(bo[0]).max().item())
    dp = float(mx.abs(pp - bp).max().item())
    dd = max(float(mx.abs(x - y).max().item()) for x, y in zip(bo, po))
    same = pt == bt
    print(f"   prefill max|diff| {dp:.3g}  decode max|diff| {dd:.3g}  (logit scale {scale:.3g})  tokens same: {same}")
    return same and dd <= 2e-2 * max(scale, 1e-3) and dp <= 2e-2 * max(scale, 1e-3)


def main():
    if len(sys.argv) > 1:
        sys.exit(0 if one(sys.argv[1]) else 1)
    ok = True
    for st in ("F=1,R=0,C=0", "F=0,R=1,C=0", "F=0,R=0,C=1", "F=1,R=0,C=0,A=1", "F=0,R=0,C=0,B=1", "F=0,R=0,C=0,G=1", "F=1,R=0,C=0,I=1", "F=0,R=0,C=0,P=1", "F=1,R=1,C=1,A=1,B=1,G=1,I=1", "F=1,R=1,C=1,A=1,B=1,G=1,I=1,P=1"):
        r = subprocess.run([sys.executable, __file__, st], capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr.strip()[-2000:])
        ok &= r.returncode == 0
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
