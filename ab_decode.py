"""Interleaved A/B of runtime settings on real plain decode, in one process (the judge for any kernel change:
isolated microbenchmarks have picked the wrong design here before).

python ab_decode.py MODEL_DIR CONFIG [CONFIG ...] [--ctx 512] [--gen 128] [--reps 5] [--out NAME]

CONFIG is a comma list of NAME=VALUE: a qwen4_kernels.FLAGS key (X=1, S=0) or a module attribute (X_RH=4).
"base" is the empty config. Every stage is patched once. Each rep draws one nonce prompt and runs every config
on it, in a rotated order; the first rep is a warm-up and is dropped. Prints the median decode tok/s per config
and whether every config produced the same tokens as the first one in each rep.
"""
import argparse, json, pathlib, random, statistics, sys, time

import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_tok  # noqa: E402


def parse(cfg):
    out = {}
    if cfg != "base":
        for part in cfg.split(","):
            k, v = part.split("=")
            out[k] = int(v)
    return out


def apply(cfg, defaults):
    for k, v in {**defaults, **cfg}.items():
        if k in K.FLAGS:
            K.FLAGS[k] = bool(v)
        else:
            assert hasattr(K, k), k
            setattr(K, k, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True, S=True, D=True),
          flush=True)
    K.FLAGS["V"] = False
    cfgs = [(c, parse(c)) for c in a.configs]
    keys = {k for _, c in cfgs for k in c}
    defaults = {k: (K.FLAGS[k] if k in K.FLAGS else getattr(K, k)) for k in keys}
    text = (HERE / "prompt_text.txt").read_text()
    random.seed(1234)
    res, same = {c: [] for c, _ in cfgs}, {c: 0 for c, _ in cfgs}
    for rep in range(a.reps + 1):
        ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
        while len(ids) < a.ctx:
            ids = ids + ids
        ids = ids[:a.ctx]
        order = cfgs[rep % len(cfgs):] + cfgs[:rep % len(cfgs)]
        toks0 = None
        for name, cfg in order:
            apply(cfg, defaults)
            first, toks = None, []
            for t in generate_step(mx.array(ids), model, max_tokens=a.gen, sampler=make_sampler(0.0)):
                if first is None:
                    first = time.perf_counter()
                toks.append(int(t[0]))
            tps = (len(toks) - 1) / (time.perf_counter() - first)
            toks0 = toks0 or toks
            if rep:
                res[name].append(tps)
                same[name] += toks == toks0
        if rep:
            print(f"rep {rep}: " + "  ".join(f"{n} {res[n][-1]:.1f}" for n, _ in cfgs), flush=True)
    apply({}, defaults)
    base = statistics.median(res[cfgs[0][0]])
    out = {}
    for name, _ in cfgs:
        m = statistics.median(res[name])
        out[name] = {"median_tps": m, "runs": res[name], "same_tokens": same[name], "reps": a.reps}
        print(f"{name:28s} median {m:5.1f} tok/s ({100 * (m / base - 1):+5.1f}% vs {cfgs[0][0]})  "
              f"same tokens as the rep's first config {same[name]}/{a.reps}", flush=True)
    if a.out:
        (HERE / "results" / f"{a.out}.json").write_text(json.dumps({"ctx": a.ctx, "gen": a.gen, "configs": out}, indent=2))


if __name__ == "__main__":
    main()
