"""A/B of the prefill stages on real prompt forwards, in one process.

python ab_prefill.py MODEL_DIR [--ctx 512 2048 4096] [--arms - Q Y YQ YQHTKU] [--reps 5] [--cache-gb 2]
                     [--no-wired] [--out NAME]

One model, every stage patched; the prefill flags are switched per forward. An arm is the letters of the stages
that are on ("-" for none): Y experts, Q dense matmuls, H n-gram lookup, T recurrence layout, K combine and
mixer-tail kernels, U Gated DeltaNet glue kernels, Z the experts on mlx's own gather kernel with bigger tiles; f = stage F fused at every row count, as it was before
2026-12-05 (not mlx-lm's bits; only to measure what running the small members on their own costs). The first arm
is the reference. A forward is what mlx-lm's prefill does: the prompt in chunks
of 2048 tokens on a growing cache, evaluating the cache states of each chunk (no logits), mx.clear_cache()
between chunks. Each rep draws one nonce prompt and runs every arm on it in a rotated order; the first rep is
dropped. Reports the median time and tokens per second of each arm, and for the last rep how far each arm's
cache states are from the reference arm's (an exact stage must be bitwise equal to the arm without it).

mlx's wired limit is set as mlx_lm.stream_generate and the server set it (--no-wired leaves it at 0, which is
what a bare generate_step call runs with; measured 2026-12-05 that costs 11% of prefill at 4096 tokens).
Writes results/<NAME>.json (default ab_prefill).
"""
import argparse, json, pathlib, random, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402

STAGES = "YQHTKUZ"


def forward(model, ids, chunk=2048):
    cache = model.make_cache()
    t = time.perf_counter()
    for i in range(0, len(ids), chunk):
        model(mx.array(ids[i:i + chunk])[None], cache=cache)
        mx.eval(M.cache_arrays(cache))
        mx.clear_cache()
    return time.perf_counter() - t, cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, nargs="*", default=[512, 2048, 4096])
    ap.add_argument("--arms", nargs="*", default=["-", "Q", "Y", "YQ", "YQHTKU"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cache-gb", type=float, default=2.0)
    ap.add_argument("--no-wired", action="store_true")
    ap.add_argument("--out", default="ab_prefill")
    a = ap.parse_args()
    arms = [(n, set(n.replace("-", ""))) for n in a.arms]
    assert all(s <= set(STAGES + "f") for _, s in arms), f"arms are letters of {STAGES}, f, or -"
    model, tok = qwen4_tok.load(a.model)
    done = K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                   Y=True, Q=True, H=True, T=True, K=True, U=True, Z=True)
    print(done, flush=True)
    have = {k: bool(done[k]) for k in STAGES}
    K.FLAGS["V"] = False
    mx.set_cache_limit(int(a.cache_gb * (1 << 30)))
    if not a.no_wired:
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    text = (HERE / "prompt_text.txt").read_text()
    random.seed(4321)
    out = {"patch": {k: (v if isinstance(v, (bool, int)) else str(v)) for k, v in done.items()},
           "wired": not a.no_wired, "ctx": {}}
    ref = arms[0][0]
    for ctx in a.ctx:
        res = {n: [] for n, _ in arms}
        last = {}
        for rep in range(a.reps + 1):
            ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
            while len(ids) < ctx:
                ids = ids + ids
            ids = ids[:ctx]
            order = arms[rep % len(arms):] + arms[:rep % len(arms)]
            for name, flags in order:
                for k in STAGES:
                    K.FLAGS[k] = (k in flags) and have[k]
                K.FLAGS["F_FUSE_ALL"] = "f" in flags
                s, cache = forward(model, ids)
                if rep:
                    res[name].append(s)
                if rep == a.reps:
                    last[name] = [x.astype(mx.float32) for x in M.cache_arrays(cache) if x is not None]
                    mx.eval(last[name])
                del cache
            if rep:
                print(f"ctx {ctx} rep {rep}: " + "  ".join(f"{n} {res[n][-1] * 1e3:.0f}" for n, _ in arms), flush=True)
        base = statistics.median(res[ref])
        row = {}
        for name, _ in arms:
            m = statistics.median(res[name])
            num = sum(float(mx.abs(x - y).sum().item()) for x, y in zip(last[name], last[ref]))
            den = sum(float(mx.abs(y).sum().item()) for y in last[ref])
            same = all(bool(mx.array_equal(x, y).item()) for x, y in zip(last[name], last[ref]))
            row[name] = {"median_s": m, "tok_per_s": ctx / m, "runs_s": res[name], "vs_ref": base / m,
                         "cache_rel_diff": num / den, "cache_bitwise_equal": same}
            print(f"ctx {ctx:5d} {name:6s} {m * 1e3:7.0f} ms  {ctx / m:6.0f} tok/s  x{base / m:.3f}  cache states vs "
                  f"{ref}: {'bitwise equal' if same else f'mean abs diff / mean abs {num / den:.2e}'}", flush=True)
        out["ctx"][ctx] = row
        del last
        mx.clear_cache()
    for k in STAGES:
        K.FLAGS[k] = have[k]
    K.FLAGS["F_FUSE_ALL"] = False
    (HERE / "results" / f"{a.out}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
