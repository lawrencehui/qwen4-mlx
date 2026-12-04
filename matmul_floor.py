"""How much of a ported Qwen4 decode step is its weight matmuls, and how much is everything between them?

python matmul_floor.py MODEL_DIR

Patched model (all stages). Three synchronous timings, median of 30 after 10 warm-ups:
  step      a real decode step at a 512-token context (logits + caches evaluated)
  matmuls   every weight-reading op of that step and nothing else: the same fused quantized matmuls, expert
            gathers, router matmul and lm_head, each fed a fixed input of the right shape, with no dependencies
            between them (so no glue kernels, no state, no attention), all evaluated in one mx.eval
  groups    the same, one group at a time (GDN in/out, attention in/out, hyper-connection mixers, experts,
            shared expert + router, lm_head), to see which matmuls cost what
step - matmuls bounds what more kernel fusion could still remove; matmuls is what only faster matmul kernels
(or fewer bytes) could remove. Writes results/matmul_floor.json.
"""
import json, pathlib, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402


def med(fn, n=30, warm=10):
    ts = []
    for i in range(n + warm):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts[warm:]) * 1e3


def main():
    model, tok = qwen4_tok.load(sys.argv[1])
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True), flush=True)
    ids = (tok.encode((HERE / "prompt_text.txt").read_text()) * 2)[:600]
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[:512]]), cache=cache), M.cache_arrays(cache))
    pos = [512]

    def step():
        mx.eval(model(mx.array([[ids[pos[0]]]]), cache=cache), M.cache_arrays(cache))
        pos[0] = 512 + (pos[0] - 511) % 60

    t_step = med(step)

    m = model.model
    d, hc = 2048, m.hc
    mx.random.seed(0)

    def rnd(*shape):
        x = mx.random.normal(shape).astype(mx.bfloat16)
        mx.eval(x)
        return x

    x, hx = rnd(1, 1, d), rnd(1, 1, hc * d)
    groups = {k: [] for k in ("gdn", "attention", "hyper_mixers", "experts", "shared_router", "lm_head")}
    for layer in m.layers:
        if layer.layer_type == "linear_attention":
            g = layer.linear_attn
            y = rnd(1, 1, g.value_dim)
            groups["gdn"] += [lambda g=g: K._qmm(x, g._fused_in), lambda g=g, y=y: g.out_proj(y)]
        else:
            at = layer.self_attn
            y = rnd(1, 1, at.n_heads * at.head_dim)
            groups["attention"] += [lambda at=at: K._qmm(x, at._fused_qkvi), lambda at=at, y=y: at.o_proj(y)]
        for gr in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            lo = rnd(1, 1, gr.lowrank)
            groups["hyper_mixers"] += [lambda gr=gr: gr.input_mix_weight_down(hx),
                                       lambda gr=gr, lo=lo: gr.input_mix_weight_up(lo)]
        mlp = layer.mlp
        idx = mx.arange(8, dtype=mx.uint32).reshape(1, 1, 8) * 31 % 256
        mx.eval(idx)
        groups["experts"] += [lambda mlp=mlp, idx=idx: mlp.switch_mlp(x, idx)]
        se = mlp.shared_expert
        hsh = rnd(1, 1, se.down_proj.weight.shape[0] and 512)
        groups["shared_router"] += [lambda se=se: K._qmm(x, se._fused_gu), lambda se=se, h=hsh: se.down_proj(h),
                                    lambda mlp=mlp: mlp.gate(x.astype(mx.float32)),
                                    lambda mlp=mlp: mlp.shared_expert_gate(x)]
    gr = m.hyper_connection_mixer
    lo = rnd(1, 1, gr.lowrank)
    groups["hyper_mixers"] += [lambda: gr.input_mix_weight_down(hx), lambda: gr.input_mix_weight_up(lo)]
    groups["lm_head"] += [lambda: model.lm_head(x)]

    out = {"step_ms": t_step, "groups_ms": {}, "ops": {k: len(v) for k, v in groups.items()}}
    for k, fns in groups.items():
        out["groups_ms"][k] = med(lambda fns=fns: mx.eval([f() for f in fns]))
    allf = [f for fns in groups.values() for f in fns]
    out["matmuls_ms"] = med(lambda: mx.eval([f() for f in allf]))
    print(f"step {t_step:.1f} ms; all matmuls alone {out['matmuls_ms']:.1f} ms ({len(allf)} ops)")
    for k, v in out["groups_ms"].items():
        print(f"  {k:14s} {v:6.2f} ms  ({out['ops'][k]} ops)")
    (HERE / "results" / "matmul_floor.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
