"""Do the prefill stages (Y: experts, Q: 64 x 64 matmul tiles) change the output distribution more than the stock
prefill path changes it by reading the prompt in two chunks instead of one?

python kl_check_prefill.py MODEL_DIR [--ctx 2048] [--steps 64] [--out NAME]

One model, every stage patched, FLAGS["Y"] and FLAGS["Q"] switched per arm. Each arm reads the same --ctx prompt
tokens, then decodes --steps teacher-forced tokens (the same continuation for every arm, so paths cannot
diverge; decode is the same kernels in every arm). Per step: KL(reference || arm) and top-1 agreement, where the
reference is both stages off and the prompt in one chunk. Arms:
  noise   both stages off, the prompt in two chunks (other kernel shapes and tile padding, same math): the float
          noise the stock prefill path already has
  Q       stage Q on, one chunk (bitwise equal matmuls: KL must be 0)
  Y       stage Y on, one chunk
  Y+Q     both on, one chunk
Also reports how far each arm's cache states after the prompt are from the reference's.
Writes results/<NAME>.json (default kl_check_prefill_<ctx>).
"""
import argparse, json, pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402
from kl_check import compare  # noqa: E402


def run(model, prompt, cont, chunks):
    cache = model.make_cache()
    step = (len(prompt) + chunks - 1) // chunks
    for i in range(0, len(prompt), step):
        out = model(mx.array([prompt[i:i + step]]), cache=cache)
        mx.eval(out, M.cache_arrays(cache))
    states = [x.astype(mx.float32) for x in M.cache_arrays(cache)]
    mx.eval(states)
    lp = lambda o: o[0, -1].astype(mx.float32) - mx.logsumexp(o[0, -1].astype(mx.float32), axis=-1, keepdims=True)  # noqa: E731
    lps = [lp(out)]
    for t in cont[:-1]:
        out = model(mx.array([[t]]), cache=cache)
        lps.append(lp(out))
        mx.eval(lps[-1])
    return lps, states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    done = K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                   Y=True, Q=True)
    print(done, flush=True)
    assert done["Y"] and done["Q"], "a prefill stage failed its self-test"
    K.FLAGS["V"] = False
    mx.set_cache_limit(2 << 30)
    ids = tok.encode((HERE / "prompt_text.txt").read_text())
    assert len(ids) >= a.ctx + a.steps, len(ids)
    prompt, cont = ids[:a.ctx], ids[a.ctx:a.ctx + a.steps]
    arms = [("reference", False, False, 1), ("noise", False, False, 2), ("Q", False, True, 1), ("Y", True, False, 1),
            ("Y+Q", True, True, 1)]
    out = {"ctx": a.ctx, "steps": a.steps, "arms": {}}
    ref = None
    for name, y, q, chunks in arms:
        K.FLAGS["Y"], K.FLAGS["Q"] = y, q
        lps, states = run(model, prompt, cont, chunks)
        if ref is None:
            ref = (lps, states)
            continue
        r = compare(ref[0], lps)
        num = sum(float(mx.abs(x - z).sum().item()) for x, z in zip(states, ref[1]))
        den = sum(float(mx.abs(z).sum().item()) for z in ref[1])
        r["cache_rel_diff"] = num / den
        r["cache_bitwise_equal"] = all(bool(mx.array_equal(x, z).item()) for x, z in zip(states, ref[1]))
        out["arms"][name] = r
        print(f"{name:6s} mean KL {r['mean_kl']:.5f}  max KL {r['max_kl']:.4f}  top-1 {r['top1']:.3f}  cache states: "
              f"{'bitwise equal' if r['cache_bitwise_equal'] else f'mean abs diff / mean abs {num / den:.2e}'}", flush=True)
        del lps, states
    K.FLAGS["Y"] = K.FLAGS["Q"] = True
    (HERE / "results" / f"{a.out or f'kl_check_prefill_{a.ctx}'}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
