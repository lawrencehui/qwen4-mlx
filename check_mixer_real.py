"""Stage M on the real weights: the fused GatedResidual vs mlx's own ops, for all 81 mixers of Qwen4-35B-A3B.

python check_mixer_real.py MODEL_DIR

1. Agreement on real hyper states (taken from a decode step at a 512-token context, one per mixer) and on random
   ones, S = 1 and 3: share of output elements that differ, and the largest difference in bf16 steps.
   (The tiny-model test has one quantization group per stream; this is the real 32-lane layout.)
2. Time of the 81 mixers in one mx.eval: fused (2 kernels each) vs the stage G path (6 kernels each).
Writes results/check_mixer_real.json.
"""
import json, pathlib, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402
from test_mixer_tiny import ulps  # noqa: E402


def med(fn, n=30, warm=10):
    ts = []
    for i in range(n + warm):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts[warm:]) * 1e3


def main():
    model, tok = qwen4_tok.load(sys.argv[1])
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=False), flush=True)
    m = model.model
    grs = [g for l in m.layers for g in (l.attn_hyper_connection, l.mlp_hyper_connection)] + [m.hyper_connection_mixer]

    # Real inputs: record what each mixer sees during one decode step.
    seen = {}
    orig = K.L.GatedResidual.__call__

    def spy(self, hyper):
        seen[id(self)] = hyper
        return orig(self, hyper)

    ids = (tok.encode((HERE / "prompt_text.txt").read_text()) * 2)[:520]
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[:512]]), cache=cache), M.cache_arrays(cache))
    K.L.GatedResidual.__call__ = spy
    mx.eval(model(mx.array([[ids[512]]]), cache=cache), list(seen.values()))
    K.L.GatedResidual.__call__ = orig
    assert len(seen) == len(grs)

    out = {}
    for label in ("real decode states", "random states S=1", "random states S=3"):
        worst, share, n, per = 0.0, 0.0, 0, []
        for i, g in enumerate(grs):
            assert K._mixer_ok(g)
            if label.startswith("real"):
                hyper = seen[id(g)]
            else:
                mx.random.seed(i)
                S = 3 if label.endswith("3") else 1
                hyper = (mx.random.normal((1, S, g.hc * g.d)) * 2).astype(mx.bfloat16)
                K.FLAGS["V"] = S > 1
            ref, got = K._orig_gr_call(g, hyper), K._mixer_call(g, hyper)
            ref, got = (ref, got) if isinstance(ref, tuple) else ((ref,), (got,))
            for r_, g_ in zip(ref, got):
                u, s = ulps(r_, g_)
                worst, share, n = max(worst, u), share + s, n + 1
        K.FLAGS["V"] = False
        out[label] = {"worst_bf16_steps": worst, "share_differ": share / n}
        print(f"1. {label}: worst {worst:.2f} bf16 steps, {100 * share / n:.3f}% of elements differ", flush=True)

    hx = seen[id(grs[0])]
    K.FLAGS["M"] = True
    out["fused_ms"] = med(lambda: mx.eval([g(hx) for g in grs]))
    K.FLAGS["M"] = False
    out["stage_g_ms"] = med(lambda: mx.eval([g(hx) for g in grs]))
    print(f"2. 81 mixers: fused {out['fused_ms']:.2f} ms, stage G path {out['stage_g_ms']:.2f} ms")
    (HERE / "results" / "check_mixer_real.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
