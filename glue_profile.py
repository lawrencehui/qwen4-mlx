"""Where the ported Qwen4 decode step's time goes, by component, with the weight matmuls taken out.

python glue_profile.py MODEL_DIR

Patched model (all stages), 512-token context. Each component runs for all its layers in ONE mx.eval, on the real
weights and real caches but with a fixed input, and with no dependency between layers:
  gdn        linear_attn(x, cache) for the 30 Gated DeltaNet layers (fused in-proj, kernel A, out-proj)
  attention  self_attn(x, cache) for the 10 QSA layers (cache trimmed back after each run)
  mixers     the 81 GatedResidual calls (hc norm, down, up, mix kernel)
  moe        router + experts + shared expert + combine/inject kernel, 40 layers
  inject     the attention-side inject, 40 layers
  ple        the one PLE layer (n-gram table lookups)
  head       embedding + lm_head
For each: kernel-launching primitives (from export_to_dot), time (median of 30), and time minus the same
component's matmul-only time from results/matmul_floor.json. Writes results/glue_profile_MPE.json (results/glue_profile_MP.json: before stage E; results/glue_profile.json is the run before stages M and P).
"""
import collections, json, pathlib, re, statistics, sys, time

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen4_exp import layers as L

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402
from profile_step import VIEWS  # noqa: E402


def med(fn, n=30, warm=10):
    ts = []
    for i in range(n + warm):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts[warm:]) * 1e3


def count(arrays, tag):
    dot = HERE / "results" / f"glue_{tag}.dot"
    mx.export_to_dot(str(dot), *arrays)
    prims = collections.Counter(re.findall(r'label ="([^"]*)", shape=rectangle', dot.read_text()))
    dot.unlink()
    return {k: v for k, v in prims.items() if k not in VIEWS}


def main():
    model, tok = qwen4_tok.load(sys.argv[1])
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True), flush=True)
    ids = (tok.encode((HERE / "prompt_text.txt").read_text()) * 2)[:600]
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[:512]]), cache=cache), M.cache_arrays(cache))
    mx.eval(model(mx.array([[ids[512]]]), cache=cache), M.cache_arrays(cache))
    m = model.model
    d, hc = 2048, m.hc
    mx.random.seed(0)

    def rnd(*shape):
        x = mx.random.normal(shape).astype(mx.bfloat16)
        mx.eval(x)
        return x

    x, hx, inj = rnd(1, 1, d), rnd(1, 1, hc * d), rnd(1, 1, hc)
    tok1 = mx.array([[ids[513]]])
    lin = [(l, c) for l, c in zip(m.layers, cache) if l.layer_type == "linear_attention"]
    att = [(l, c) for l, c in zip(m.layers, cache) if l.layer_type != "linear_attention"]

    def gdn():
        outs = []
        for l, c in lin:
            tmp = ArraysCache(2)
            tmp.cache = [c[0], c[1]]
            outs += [l.linear_attn(x, None, tmp), tmp[0], tmp[1]]
        return outs

    def attention():
        outs = []
        for l, c in att:
            outs += [l.self_attn(x, None, c)] + M.cache_arrays([c])
        return outs

    def attention_done():
        for _, c in att:
            c.trim(1)

    def mixers():
        outs = []
        for l in m.layers:
            for gr in (l.attn_hyper_connection, l.mlp_hyper_connection):
                outs += list(gr(hx))
        return outs + [m.hyper_connection_mixer(hx)]

    def moe():
        outs = []
        for l in m.layers:
            ye, w, g, sh = K._moe_parts(l.mlp, x)
            (h_out,) = K._combine_kernel(8, d, hc)(
                inputs=[ye.reshape(-1), w.reshape(-1).astype(mx.float32), g.reshape(-1).astype(mx.bfloat16),
                        sh.reshape(-1), hx.reshape(-1), inj.reshape(-1)],
                grid=(d, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, 1, hc * d)], output_dtypes=[hx.dtype])
            outs.append(h_out)
        return outs

    def inject():
        return [L._inject(hx, x, inj) for _ in m.layers]

    ple_layer, ple_cache = next((l, c) for l, c in zip(m.layers, cache) if l.ple is not None)

    def ple():
        tmp = ArraysCache(4)
        tmp.cache = list(ple_cache.cache)
        return [ple_layer.ple(hx, tok1, tmp, mask=None), tmp[2], tmp[3]]

    def head():
        return [mx.tile(m.embed_tokens(tok1), (1, 1, hc)), model.lm_head(x)]

    comps = {"gdn": (gdn, None), "attention": (attention, attention_done), "mixers": (mixers, None),
             "moe": (moe, None), "inject": (inject, None), "ple": (ple, None), "head": (head, None)}
    floor = json.loads((HERE / "results" / "matmul_floor.json").read_text())["groups_ms"]
    mm = {"gdn": floor["gdn"], "attention": floor["attention"], "mixers": floor["hyper_mixers"],
          "moe": floor["experts"] + floor["shared_router"], "inject": 0.0, "ple": 0.0, "head": floor["lm_head"]}
    out = {}
    for name, (fn, done) in comps.items():
        arrs = fn()
        prims = count(arrs, name)
        mx.eval(arrs)
        if done:
            done()

        def run(fn=fn, done=done):
            mx.eval(fn())
            if done:
                done()

        t = med(run)
        n = sum(prims.values())
        out[name] = {"ms": t, "kernels": n, "matmul_ms": mm[name], "glue_ms": t - mm[name],
                     "top": dict(sorted(prims.items(), key=lambda kv: -kv[1])[:8])}
        print(f"{name:10s} {t:6.2f} ms  {n:5d} kernels  matmuls {mm[name]:5.2f} ms  rest {t - mm[name]:5.2f} ms  "
              f"{out[name]['top']}", flush=True)
    tot = sum(v["ms"] for v in out.values())
    print(f"sum of components {tot:.1f} ms, {sum(v['kernels'] for v in out.values())} kernels")
    (HERE / "results" / "glue_profile_MPE.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
