"""Unpatched mlx-lm against the port's two profiles, through mlx-lm's generate_step, in one process.

python bench_profiles.py MODEL_DIR [--ctx 512 4096] [--gen 128] [--runs 5] [--no-wired] [--out NAME]

  stock   the model as mlx-lm loads it (measured first: the patch cannot be undone)
  exact   every stage whose output is unpatched mlx-lm's bits (qwen4_kernels.set_profile("exact"))
  fast    the float stages M, E and Y too, and stage F fused at every row count

Per context length: --runs nonce prompts (plus one warm-up that is dropped), the same prompts for all three.
stock runs them first; then exact and fast run them in alternating order. Greedy, --gen tokens.
prefill = prompt tokens / time to first token, decode = (n - 1) / time from first to last token.
For every prompt the exact profile's tokens must be the stock tokens (reported: identical k of n); for fast the
number of identical runs and the first differing position are reported.

mlx's wired limit is set as mlx_lm.stream_generate and the server set it (--no-wired: left at 0, as a bare
generate_step call runs). stock and the two profiles are minutes apart, not interleaved: the 1-minute load is
printed at the start of each block. Writes results/<NAME>.json (default bench_profiles).
"""
import argparse, json, os, pathlib, random, statistics, sys, time

import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_tok  # noqa: E402


def run(model, ids, gen):
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    first, toks = None, []
    for t in generate_step(mx.array(ids), model, max_tokens=gen, sampler=make_sampler(0.0)):
        if first is None:
            first = time.perf_counter()
        toks.append(int(t[0]))
    t1 = time.perf_counter()
    return {"prefill_tps": len(ids) / (first - t0), "decode_tps": (len(toks) - 1) / (t1 - first),
            "ttft_s": first - t0, "peak_mem_gb": mx.get_peak_memory() / 1e9, "tokens": toks}


def first_diff(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, nargs="+", default=[512, 4096])
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--no-wired", action="store_true")
    ap.add_argument("--out", default="bench_profiles")
    ap.add_argument("--text", default=str(HERE / "prompt_text.txt"), help="the prompt text (repeated to --ctx)")
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    if not a.no_wired:
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    text = pathlib.Path(a.text).read_text()
    random.seed(20261205)
    prompts = {}
    for n in a.ctx:
        prompts[n] = []
        for _ in range(a.runs + 1):
            ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
            while n and len(ids) < n:  # --ctx 0: the whole prompt, neither repeated nor cut
                ids = ids + ids
            prompts[n].append(ids[:n] if n else ids)
    res = {n: {"stock": [], "exact": [], "fast": []} for n in a.ctx}
    load = lambda: os.getloadavg()[0]  # noqa: E731

    print(f"stock (1-minute load {load():.1f})", flush=True)
    for n in a.ctx:
        for i, ids in enumerate(prompts[n]):
            r = run(model, ids, a.gen)
            if i:
                res[n]["stock"].append(r)
                print(f"  ctx {n} run {i}: prefill {r['prefill_tps']:.0f} decode {r['decode_tps']:.1f}", flush=True)

    import qwen4_kernels as K
    done = K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                   Y=True, Q=True, H=True, T=True, K=True, Z=True)
    print(done, flush=True)
    print(f"exact and fast (1-minute load {load():.1f})", flush=True)
    for n in a.ctx:
        for i, ids in enumerate(prompts[n]):
            for prof in (("exact", "fast") if i % 2 else ("fast", "exact")):
                K.set_profile(prof)
                r = run(model, ids, a.gen)
                if i:
                    r["first_diff_vs_stock"] = first_diff(r["tokens"], res[n]["stock"][i - 1]["tokens"])
                    res[n][prof].append(r)
                    print(f"  ctx {n} run {i} {prof}: prefill {r['prefill_tps']:.0f} decode {r['decode_tps']:.1f} "
                          f"first token that differs from stock: {r['first_diff_vs_stock']}", flush=True)
    K.set_profile("fast")
    out = {"patch": {k: (v if isinstance(v, (bool, int)) else str(v)) for k, v in done.items()},
           "wired": not a.no_wired, "gen": a.gen, "mlx": mx.__version__, "ctx": {}}
    for n in a.ctx:
        row = {}
        base = None
        for prof in ("stock", "exact", "fast"):
            rs = res[n][prof]
            m = {k: statistics.median(r[k] for r in rs) for k in ("prefill_tps", "decode_tps", "ttft_s", "peak_mem_gb")}
            if prof != "stock":
                m["identical_to_stock"] = sum(r["first_diff_vs_stock"] is None for r in rs)
                m["first_diffs"] = [r["first_diff_vs_stock"] for r in rs]
            m["runs"] = [{k: v for k, v in r.items() if k != "tokens"} for r in rs]
            row[prof] = m
            base = base or m
            same = "" if prof == "stock" else f"  tokens identical to stock in {m['identical_to_stock']} of {len(rs)} runs"
            print(f"ctx {n:5d} {prof:5s}  prefill {m['prefill_tps']:6.0f} tok/s (x{m['prefill_tps'] / base['prefill_tps']:.2f})  "
                  f"decode {m['decode_tps']:5.1f} tok/s (x{m['decode_tps'] / base['decode_tps']:.2f})  "
                  f"peak {m['peak_mem_gb']:.1f} GB{same}", flush=True)
        out["ctx"][n] = row
    (HERE / "results" / f"{a.out}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
