"""Is the port's output distribution as close to stock as stock is to itself? (the Qwen3.6 fuse_check2 protocol)

python kl_check.py MODEL_DIR [--stages F=1,R=1,C=1,A=1,B=1,G=1,I=1]

256-token prompt, then 64 teacher-forced decode steps on a fixed continuation (the same tokens for every arm, so
paths cannot diverge). Per step: KL(stock || arm) and top-1 agreement.
  noise : stock, prompt read in 2 chunks (different kernel shapes, same math) vs stock in 1 chunk
  port  : patched model vs stock in 1 chunk
If port's mean KL and top-1 sit inside the noise row, the port changes float behaviour no more than stock's own
chunking does. Writes results/kl_check.json.
"""
import argparse, json, pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_tok  # noqa: E402


def logprobs_run(model, prompt, cont, chunks=1):
    cache = model.make_cache()
    step = (len(prompt) + chunks - 1) // chunks
    for i in range(0, len(prompt), step):
        out = model(mx.array([prompt[i:i + step]]), cache=cache)
        mx.eval(out)
    lps = [(out[0, -1].astype(mx.float32) - mx.logsumexp(out[0, -1].astype(mx.float32), axis=-1, keepdims=True))]
    for t in cont[:-1]:
        out = model(mx.array([[t]]), cache=cache)
        lps.append((out[0, -1].astype(mx.float32) - mx.logsumexp(out[0, -1].astype(mx.float32), axis=-1, keepdims=True)))
    mx.eval(lps)
    return lps


def compare(ref, new):
    kls, top = [], []
    for a, b in zip(ref, new):
        kls.append(float((mx.exp(a) * (a - b)).sum().item()))
        top.append(int(mx.argmax(a).item()) == int(mx.argmax(b).item()))
    return {"mean_kl": sum(kls) / len(kls), "max_kl": max(kls), "top1": sum(top) / len(top)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--stages", default="F=1,R=1,C=1,A=1,B=1,G=1,I=1")
    ap.add_argument("--out", default="kl_check", help="results/<out>.json")
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    ids = tok.encode((HERE / "prompt_text.txt").read_text())
    prompt, cont = ids[:256], ids[256:256 + 64]
    ref = logprobs_run(model, prompt, cont, 1)
    out = {"noise_2chunk": compare(ref, logprobs_run(model, prompt, cont, 2))}
    import qwen4_kernels as K
    kw = {k: bool(int(v)) for k, v in (p.split("=") for p in a.stages.split(","))}
    out["patch"] = K.patch(model, **kw)
    out["port"] = compare(ref, logprobs_run(model, prompt, cont, 1))
    for k in ("noise_2chunk", "port"):
        print(f"{k:13s} mean KL {out[k]['mean_kl']:.5f}  max KL {out[k]['max_kl']:.4f}  top-1 {out[k]['top1']:.3f}")
    (HERE / "results" / f"{a.out}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
