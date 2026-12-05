"""Free-running greedy output: how often does it change when the prefill changes, and is the expert kernel
(stage Y) any different from the stock path reading the prompt in other chunks?

python probes/greedy_divergence.py MODEL_DIR [--ctx 512 4096] [--prompts 6] [--gen 128] [--out NAME]

Per nonce prompt, mlx_lm generate_step, greedy, --gen tokens, four times:
  stock        stages Y and Q off, prompt in chunks of 2048 (the reference)
  stock chunks stages Y and Q off, prompt in chunks of 256 (ctx <= 1024) or 1024: the same math through other
               kernel shapes, the float noise the stock path already has
  Q            stage Q on (bitwise equal matmuls: the tokens must be identical)
  Y+Q          both on
Reports, per arm, in how many prompts the tokens equal the reference's and where they first differ.
Writes results/<NAME>.json (default greedy_divergence).
"""
import argparse, json, pathlib, random, sys

import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_tok  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, nargs="*", default=[512, 4096])
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--out", default="greedy_divergence")
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    done = K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                   Y=True, Q=True)
    print(done, flush=True)
    assert done["Y"] and done["Q"], "a prefill stage failed its self-test"
    K.FLAGS["V"] = False
    text = (HERE / "prompt_text.txt").read_text()
    random.seed(99)
    out = {}
    for n in a.ctx:
        alt = 256 if n <= 1024 else 1024
        arms = [("stock", False, False, 2048), ("stock chunks", False, False, alt), ("Q", False, True, 2048),
                ("Y+Q", True, True, 2048)]
        diffs = {name: [] for name, *_ in arms[1:]}
        for p in range(a.prompts):
            ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
            while len(ids) < n:
                ids = ids + ids
            ids = ids[:n]
            ref = None
            for name, y, q, step in arms:
                K.FLAGS["Y"], K.FLAGS["Q"] = y, q
                toks = [int(t[0]) for t in generate_step(mx.array(ids), model, max_tokens=a.gen,
                                                         sampler=make_sampler(0.0), prefill_step_size=step)]
                if ref is None:
                    ref = toks
                    continue
                diffs[name].append(next((i for i, (u, v) in enumerate(zip(toks, ref)) if u != v), None))
            print(f"ctx {n} prompt {p}: first difference from stock: " +
                  "  ".join(f"{k} {v[-1]}" for k, v in diffs.items()), flush=True)
        for name, d in diffs.items():
            print(f"ctx {n:5d} {name:12s} identical to stock in {sum(x is None for x in d)}/{len(d)} prompts "
                  f"over {a.gen} tokens; first differences at {[x for x in d if x is not None]}"
                  + (f" (chunks of {alt})" if name == "stock chunks" else ""), flush=True)
        out[str(n)] = {"alt_chunk": alt, "first_diff": diffs}
    K.FLAGS["Y"] = K.FLAGS["Q"] = True
    (HERE / "results" / f"{a.out}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
