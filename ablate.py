"""Cumulative ablation of qwen4_kernels on the real Qwen4-35B-A3B, one model load.

python ablate.py MODEL_DIR [--ctx 512] [--gen 128] [--runs 4]

Arms, in order (each: bench.py's timing, greedy, run 1 discarded, median/max of warm runs, same nonces):
  stock            mlx_lm qwen4_exp as shipped (PR 2140 applied)
  F+C              exact projection fusion + compiled elementwise chains
  +R +A +B +G +I   router kernel, fused GDN kernel, MoE combine+inject kernel, hyper-connection mix kernel,
                   constant gather_qmm lhs indices (runtime flags, toggled cumulatively after one patch)
Also records the greedy tokens of every run, so each arm can be checked against stock token for token.
Writes results/ablate_<ctx>.json.
"""
import argparse, json, pathlib, random, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402
import qwen4_kernels as K  # noqa: E402
import qwen4_tok  # noqa: E402


def arm(model, encode, name, ctx, gen, runs, seed):
    random.seed(seed)
    rs = []
    for i in range(runs):
        r = bench.one(model, encode, ctx, gen, random.randrange(10**9), None)
        r["warm"] = i > 0
        rs.append(r)
    warm = [r for r in rs if r["warm"]]
    s = {k: {"median": statistics.median(r[k] for r in warm), "max": max(r[k] for r in warm)}
         for k in ("prefill_tps", "decode_tps")}
    print(f"{name:10s} decode {s['decode_tps']['median']:6.1f} (max {s['decode_tps']['max']:6.1f})  "
          f"prefill {s['prefill_tps']['median']:6.0f}  peak {max(r['peak_mem_gb'] for r in warm):.1f} GB", flush=True)
    return {"runs": rs, "summary": s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    enc = tok.encode
    out = {"model": a.model, "ctx": a.ctx, "gen": a.gen, "arms": {}}
    out["arms"]["stock"] = arm(model, enc, "stock", a.ctx, a.gen, a.runs, a.seed)
    print("patch:", K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True), flush=True)
    flags = ["R", "A", "B", "G", "I"]
    for f in flags:
        K.FLAGS[f] = False
    out["arms"]["F+C"] = arm(model, enc, "F+C", a.ctx, a.gen, a.runs, a.seed)
    for f in flags:
        K.FLAGS[f] = True
        out["arms"]["+" + f] = arm(model, enc, "+" + f, a.ctx, a.gen, a.runs, a.seed)
    ref = [r["tokens"] for r in out["arms"]["stock"]["runs"]]
    for name, v in out["arms"].items():
        same = [r["tokens"] == t for r, t in zip(v["runs"], ref)]
        v["tokens_match_stock"] = same
        print(f"{name:10s} greedy tokens identical to stock: {sum(same)}/{len(same)} runs")
    p = HERE / "results" / f"ablate_{a.ctx}.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p)


if __name__ == "__main__":
    main()
