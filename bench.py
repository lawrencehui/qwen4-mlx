"""Decode and prefill tok/s for an MLX model, following the llm-research benchmark protocol.

python bench.py MODEL_DIR --label NAME [--ctx 512 4096] [--gen 128] [--runs 4] [--kv-bits 8] [--patch MOD]

- Same raw text for every engine, cut to exact token counts; a per-run nonce defeats prompt caches.
- Greedy decoding through mlx_lm.generate.generate_step (the loop stream_generate wraps; it pipelines with
  async_eval). Prefill = prompt tokens / time to the first token; decode = (n-1) / time from first to last token.
- Run 1 is discarded (cold kernels); prefill and decode are reported separately, median and max over warm runs.
- A model dir with tiktoken.model loads through qwen4_tok (no checkpoint remote code).
- Writes results/<label>.json; the caller checks the file, not the exit code.
"""
import argparse, importlib, json, pathlib, random, statistics, sys, time

import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TEXT = (HERE / "prompt_text.txt").read_text()


def load_any(path):
    if (pathlib.Path(path) / "tiktoken.model").exists():
        import qwen4_tok
        model, tok = qwen4_tok.load(path)
        return model, tok.encode
    from mlx_lm import load
    model, tok = load(path)
    return model, tok.encode


def prompt_ids(encode, n, nonce):
    ids = encode(f"[run {nonce}] " + TEXT)
    while len(ids) < n:
        ids = ids + ids
    return ids[:n]


def one(model, encode, n_ctx, n_gen, nonce, kv_bits):
    ids = prompt_ids(encode, n_ctx, nonce)
    kw = {"kv_bits": kv_bits} if kv_bits else {}
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    first, toks = None, []
    for tok, _ in generate_step(mx.array(ids), model, max_tokens=n_gen, sampler=make_sampler(0.0), **kw):
        if first is None:
            first = time.perf_counter()
        toks.append(int(tok))
    n = len(toks)
    t1 = time.perf_counter()
    return {"ctx": n_ctx, "gen_tokens": n, "prefill_tps": n_ctx / (first - t0),
            "decode_tps": (n - 1) / (t1 - first), "ttft_s": first - t0, "total_s": t1 - t0,
            "peak_mem_gb": mx.get_peak_memory() / 1e9, "tokens": toks, "nonce": nonce}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[512, 4096])
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--kv-bits", type=int, default=None)
    ap.add_argument("--patch", default=None, help="module:kwargs, e.g. qwen4_kernels:F=1,R=1,C=1")
    ap.add_argument("--seed", type=int, default=1234, help="nonce RNG seed, so arms see the same prompts")
    a = ap.parse_args()
    random.seed(a.seed)

    t = time.perf_counter()
    model, encode = load_any(a.model)
    load_s = time.perf_counter() - t
    patched = None
    if a.patch:
        mod, _, kw = a.patch.partition(":")
        kwargs = {k: bool(int(v)) for k, v in (p.split("=") for p in kw.split(",") if p)}
        patched = importlib.import_module(mod).patch(model, **kwargs)
        print("patch:", a.patch, patched, flush=True)
    print(f"loaded in {load_s:.1f}s, active mem {mx.get_active_memory()/1e9:.1f} GB", flush=True)

    out = {"label": a.label, "model": a.model, "load_s": load_s, "gen": a.gen, "kv_bits": a.kv_bits,
           "patch": a.patch, "patched": patched, "mlx": mx.__version__,
           "active_mem_gb": mx.get_active_memory() / 1e9, "results": {}}
    for n in a.ctx:
        runs = []
        for i in range(a.runs):
            r = one(model, encode, n, a.gen, random.randrange(10**9), a.kv_bits)
            r["warm"] = i > 0
            runs.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "tokens"}), flush=True)
        warm = [r for r in runs if r["warm"]]
        summ = {k: {"median": statistics.median(r[k] for r in warm), "max": max(r[k] for r in warm)}
                for k in ("prefill_tps", "decode_tps")}
        summ["all_full_length"] = all(r["gen_tokens"] == a.gen for r in warm)
        out["results"][str(n)] = {"runs": runs, "summary": summ}
        print(n, json.dumps(summ), flush=True)
    p = HERE / "results" / f"{a.label}.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p)


if __name__ == "__main__":
    sys.exit(main())
