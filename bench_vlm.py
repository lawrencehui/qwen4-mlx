"""bench.py's protocol through mlx-vlm 0.8.3 (run with .venv-vlm): plain decode, or native Qwen4 MTP speculation.

python bench_vlm.py MODEL_DIR --label NAME [--mtp] [--block N] [--ctx 512 4096] [--gen 128] [--runs 4]

Same prompt text, nonce, greedy decoding and timing as bench.py; the tokenizer is qwen4_tok (no remote code), and
the model loads with trust_remote_code=False. With --mtp the drafter is the checkpoint's bundled MTP head
(load_drafter(kind="mtp")); --block sets the draft block size (mlx-vlm's default otherwise).
Also records the greedy tokens of each run so MTP output can be checked against plain decode.
"""
import argparse, json, pathlib, random, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_tok  # noqa: E402
from mlx_vlm.generate.ar import generate_step  # noqa: E402
from mlx_vlm.utils import load_model  # noqa: E402

TEXT = (HERE / "prompt_text.txt").read_text()


def one(model, tok, n_ctx, n_gen, nonce, draft, block):
    ids = tok.encode(f"[run {nonce}] " + TEXT)
    while len(ids) < n_ctx:
        ids = ids + ids
    ids = ids[:n_ctx]
    kw = {}
    if draft is not None:
        kw = {"draft_model": draft, "draft_kind": "mtp"}
        if block:
            kw["draft_block_size"] = block
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    first, toks = None, []
    for t, _ in generate_step(mx.array([ids]), model, None, None, max_tokens=n_gen, temperature=0.0, **kw):
        if first is None:
            first = time.perf_counter()
        toks.append(int(t.item()) if hasattr(t, "item") else int(t))
    t1 = time.perf_counter()
    n = len(toks)
    acc = {}
    if draft is not None:
        acc = {"accept_lens": [int(x) for x in getattr(draft, "accept_lens", [])],
               "draft_lens": [int(x) for x in getattr(draft, "draft_lens", [])]}
    return {**acc, "ctx": n_ctx, "gen_tokens": n, "prefill_tps": n_ctx / (first - t0),
            "decode_tps": (n - 1) / (t1 - first), "ttft_s": first - t0, "total_s": t1 - t0,
            "peak_mem_gb": mx.get_peak_memory() / 1e9, "tokens": toks, "nonce": nonce}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--label", required=True)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--ctx", type=int, nargs="+", default=[512, 4096])
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234, help="nonce RNG seed, so arms see the same prompts")
    a = ap.parse_args()
    random.seed(a.seed)

    t = time.perf_counter()
    model = load_model(pathlib.Path(a.model))
    tok = qwen4_tok.Tok(a.model)
    draft = None
    if a.mtp:
        # mlx-vlm 0.8.3 registers the Qwen4 MTP splitter under "qwen4_exp" only; this checkpoint says "qwen4_moe",
        # so load_drafter() falls back to loading the whole target model as the "drafter". Ask for the splitter.
        from mlx_vlm.speculative.drafters import _read_drafter_config
        from mlx_vlm.speculative.drafters.mtp_split import get_mtp_splitter
        cfg = _read_drafter_config(pathlib.Path(a.model))
        sp = get_mtp_splitter("qwen4_exp", source_config=cfg)
        assert sp is not None, "no qwen4_exp MTP splitter"
        draft = sp.load(pathlib.Path(a.model), source_config=cfg)
        # The target already runs on mlx_vlm.models.qwen4_exp classes; only its label says qwen4_moe_text, which the
        # drafter's compatibility check rejects. Greedy MTP output is compared token for token with plain decode.
        lm = getattr(model, "language_model", model)
        if str(lm.args.model_type).startswith("qwen4_moe"):
            lm.args.model_type = "qwen4_exp_text"
        print("drafter:", type(draft).__name__, flush=True)
    load_s = time.perf_counter() - t
    print(f"loaded in {load_s:.1f}s, active mem {mx.get_active_memory()/1e9:.1f} GB", flush=True)

    out = {"label": a.label, "model": a.model, "engine": "mlx-vlm 0.8.3", "mtp": a.mtp, "block": a.block,
           "load_s": load_s, "gen": a.gen, "active_mem_gb": mx.get_active_memory() / 1e9, "results": {}}
    for n in a.ctx:
        runs = []
        for i in range(a.runs):
            r = one(model, tok, n, a.gen, random.randrange(10**9), draft, a.block)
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
