"""MTP speculative decode on the ported Qwen4 (qwen4_mtp), against plain decode on the same loaded model.

python bench_mtp.py MODEL_DIR --label NAME [--ctx 512 4096] [--blocks 2 3 4] [--gen 128] [--runs 4]
                    [--text FILE] [--vocab FILE.json] [--no-patch] [--no-prefill] [--prefill-ab]

One model load. Per context and run (run 1 discarded), the same nonce prompt goes through every arm, one after
the other: "ar" = mlx_lm generate_step on the patched model (the ablation's last row), then "mtpB" for each
block B. Prefill = prompt tokens / time to first token (for MTP that includes the head's own prefill);
decode = (n-1) / time from first to last token. Greedy. Each MTP run records how many drafts stood and where
its tokens first differ from the "ar" tokens of the same prompt.
--prefill-ab adds the arm "ar_stockprefill": "ar" with the prefill stages Y and Q switched off for that call, on
the same prompt, the two in alternating order. --exact runs the exact profile (no M, E, Y). mlx's wired limit is
set as mlx_lm.stream_generate sets it unless --no-wired (results before 2026-12-05 13:00 were measured without).
Writes results/<label>.json.
"""
import argparse, json, pathlib, random, statistics, sys, time

import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402


def timed(gen, n_ctx):
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    first, toks = None, []
    for t in gen:
        if first is None:
            first = time.perf_counter()
        toks.append(int(t[0]) if isinstance(t, tuple) else int(t))
    t1 = time.perf_counter()
    n = len(toks)
    return {"ctx": n_ctx, "gen_tokens": n, "prefill_tps": n_ctx / (first - t0), "decode_tps": (n - 1) / (t1 - first),
            "ttft_s": first - t0, "peak_mem_gb": mx.get_peak_memory() / 1e9, "tokens": toks}


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[512, 4096])
    ap.add_argument("--blocks", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--text", default=str(HERE / "prompt_text.txt"))
    ap.add_argument("--loop", default="both", choices=["plain", "pipelined", "both"],
                    help="MTP loop: generate (sync rounds), generate_pipelined (next round built ahead), or both")
    ap.add_argument("--adaptive", action="store_true", help="add an arm: pipelined, block picked per round")
    ap.add_argument("--vocab", default=None, help="JSON list of token ids: the head's draft vocabulary")
    ap.add_argument("--no-patch", action="store_true", help="stock mlx_lm target (verify without the kernels)")
    ap.add_argument("--no-mixer", action="store_true", help="without stage M (the fused hyper-connection mixer)")
    ap.add_argument("--no-ple", action="store_true", help="without stage P (the fused n-gram lookup)")
    ap.add_argument("--no-router", action="store_true", help="without stage E (router logits kernel)")
    ap.add_argument("--no-expert", action="store_true", help="without stage X (the experts' matmuls as direct kernels)")
    ap.add_argument("--no-prefill", action="store_true", help="without the prefill stages Y and Q")
    ap.add_argument("--prefill-ab", action="store_true", help="add the arm ar_stockprefill (stages Y and Q off)")
    ap.add_argument("--exact", action="store_true",
                    help="the exact profile: without the float stages M, E, Y (output is unpatched mlx-lm's bits)")
    ap.add_argument("--no-wired", action="store_true",
                    help="leave mlx's wired limit at 0 (mlx_lm.stream_generate and the server set it)")
    a = ap.parse_args()
    random.seed(a.seed)
    text = pathlib.Path(a.text).read_text()

    model, tok = qwen4_tok.load(a.model)
    if not a.no_wired:
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    patched = None
    if not a.no_patch:
        patched = K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=not a.no_mixer,
                          P=not a.no_ple, E=not a.no_router, X=not a.no_expert, Y=not a.no_prefill,
                          Q=not a.no_prefill, H=not a.no_prefill, T=not a.no_prefill, K=not a.no_prefill, Z=not a.no_prefill)
        K.set_profile("exact" if a.exact else "fast")
    else:
        M.commit = M.commit_stock
    vocab = json.loads(pathlib.Path(a.vocab).read_text()) if a.vocab else None
    head = M.load_drafter(a.model, model, fuse=not a.no_patch).bind(model, vocab)
    print(f"patched {patched}; draft vocab {len(vocab) if vocab else 'full'}; "
          f"active mem {mx.get_active_memory() / 1e9:.1f} GB", flush=True)

    loops = {"plain": [(M.generate, "mtp")], "pipelined": [(M.generate_pipelined, "pmtp")],
             "both": [(M.generate, "mtp"), (M.generate_pipelined, "pmtp")]}[a.loop]
    out = {"label": a.label, "model": a.model, "text": a.text, "gen": a.gen, "patched": patched,
           "vocab": len(vocab) if vocab else None, "mlx": mx.__version__, "results": {}}
    for n in a.ctx:
        arms = {}
        for i in range(a.runs):
            ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
            while n and len(ids) < n:  # --ctx 0: the whole prompt, neither repeated nor cut
                ids = ids + ids
            ids = ids[:n] if n else ids
            K.FLAGS["V"] = False
            pre = (K.FLAGS["Y"], K.FLAGS["Q"]) if patched else (False, False)
            ab = a.prefill_ab and any(pre)
            r = r0 = None
            for stock in ([True, False] if i % 2 else [False, True]) if ab else [False]:
                if stock:
                    K.FLAGS["Y"] = K.FLAGS["Q"] = False
                x = timed(generate_step(mx.array(ids), model, max_tokens=a.gen, sampler=make_sampler(0.0)), len(ids))
                if stock:
                    K.FLAGS["Y"], K.FLAGS["Q"] = pre
                    r0 = x
                else:
                    r = x
            r["warm"] = i > 0
            arms.setdefault("ar", []).append(r)
            print("ar", json.dumps({k: v for k, v in r.items() if k != "tokens"}), flush=True)
            if r0 is not None:
                r0["warm"] = i > 0
                r0["first_diff_vs_ar"] = first_diff(r0["tokens"], r["tokens"])
                arms.setdefault("ar_stockprefill", []).append(r0)
                print("ar_stockprefill", json.dumps({k: v for k, v in r0.items() if k != "tokens"}), flush=True)
            todo = [(b, g, t) for b in a.blocks for g, t in loops]
            if a.adaptive:
                todo.append(("A", M.generate_pipelined, "pmtp"))
            for b, gen, tag in todo:
                stats = []
                blk = M.adaptive_block if b == "A" else b
                m = timed(gen(model, head, ids, a.gen, block=blk, stats=stats), len(ids))
                m["warm"] = i > 0
                m["drafted"] = sum(d for d, _ in stats)
                m["accepted"] = sum(x for _, x in stats)
                m["rounds"] = len(stats)
                m["first_diff_vs_ar"] = first_diff(m["tokens"], r["tokens"])
                arms.setdefault(f"{tag}{b}", []).append(m)
                print(f"{tag}{b}", json.dumps({k: v for k, v in m.items() if k != "tokens"}), flush=True)
        res = {}
        for name, runs in arms.items():
            warm = [x for x in runs if x["warm"]]
            s = {k: statistics.median(x[k] for x in warm) for k in ("prefill_tps", "decode_tps")}
            if name == "ar_stockprefill":
                s["same_as_ar"] = sum(x["first_diff_vs_ar"] is None for x in warm)
                s["runs"] = len(warm)
            elif name != "ar":
                s["accept_rate"] = sum(x["accepted"] for x in warm) / max(1, sum(x["drafted"] for x in warm))
                s["tokens_per_round"] = sum(x["gen_tokens"] - 1 for x in warm) / sum(x["rounds"] for x in warm)
                s["same_as_ar"] = sum(x["first_diff_vs_ar"] is None for x in warm)
                s["runs"] = len(warm)
            res[name] = {"summary": s, "runs": runs}
            print(n, name, json.dumps(s), flush=True)
        out["results"][str(n)] = res
    p = HERE / "results" / f"{a.label}.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p)


if __name__ == "__main__":
    sys.exit(main())
