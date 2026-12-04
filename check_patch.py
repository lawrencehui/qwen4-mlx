"""Does qwen4_kernels.patch change the model's outputs? Compares logits for a prompt and 32 greedy decode steps,
stock vs patched, on the same loaded weights (patch applied in place after the stock pass).

python check_patch.py MODEL_DIR [--stages F=1,R=1,C=1,A=1,B=1,G=1,I=1]
Reports max |logit diff| per step and whether the greedy tokens agree. Stage F is meant to be exact up to kernel
float behaviour; R reorders the top-k softmax (float32 both ways); C lets MLX fuse elementwise ops (bf16 rounding
can move). Pass criterion: identical greedy tokens over the 32 steps and max diff small relative to logit scale.
"""
import argparse, pathlib, sys

import mlx.core as mx
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import qwen4_tok

HERE = pathlib.Path(__file__).resolve().parent


def run(model, ids, n=32):
    cache = model.make_cache()
    logits = model(mx.array([ids]), cache=cache)[:, -1]
    out, toks = [logits.astype(mx.float32)], []
    for _ in range(n):
        t = int(mx.argmax(logits, axis=-1).item())
        toks.append(t)
        logits = model(mx.array([[t]]), cache=cache)[:, -1]
        out.append(logits.astype(mx.float32))
    mx.eval(out)
    return out, toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--stages", default="F=1,R=1,C=1,A=1,B=1,G=1,I=1")
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    ids = tok.encode((HERE / "prompt_text.txt").read_text())[:300]
    ref, rt = run(model, ids)
    import qwen4_kernels
    kw = {k: bool(int(v)) for k, v in (p.split("=") for p in a.stages.split(","))}
    print("patch:", qwen4_kernels.patch(model, **kw))
    new, nt = run(model, ids)
    diffs = [float(mx.abs(x - y).max().item()) for x, y in zip(ref, new)]
    scale = float(mx.abs(ref[0]).max().item())
    print(f"logit scale {scale:.2f}; max diff per step: {[round(d, 4) for d in diffs]}")
    first = next((i for i, (x, y) in enumerate(zip(rt, nt)) if x != y), None)
    print(f"greedy tokens agree: {rt == nt} (first divergence at step {first})")
    print("ref :", repr(tok.decode(rt)))
    print("new :", repr(tok.decode(nt)))


if __name__ == "__main__":
    main()
