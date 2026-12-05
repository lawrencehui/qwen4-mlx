"""Does the MTP verify + rollback path give the same distributions as one-token decode, on the real weights?

python kl_check_mtp.py MODEL_DIR

Patched model (all stages). 256-token prompt, then 96 teacher-forced continuation tokens, so no path can diverge.
  ref    : one token per forward (the decode path)
  noise  : the same, with the prompt read in 2 chunks (float noise floor of this model)
  verify : tokens fed in verify blocks of 3 (FLAGS["V"]); after each block commit() keeps 1, 2 or 3 tokens in turn
           and the rest are fed again, so every later logit depends on rolled-back state
Per position: KL(ref || arm) and top-1 agreement. Writes results/kl_check_mtp.json.
"""
import json, pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402
from kl_check import compare  # noqa: E402


def lp(model, hyper):
    x = model.lm_head(model.model.hyper_connection_mixer(hyper)).astype(mx.float32)
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def run_single(model, prompt, cont, chunks):
    cache = model.make_cache()
    step = (len(prompt) + chunks - 1) // chunks
    for i in range(0, len(prompt), step):
        h = M.target_hyper(model, mx.array([prompt[i:i + step]]), cache)
        mx.eval(h, M.cache_arrays(cache))
    lps = [lp(model, h[:, -1:])[0, 0]]
    for t in cont[:-1]:
        lps.append(lp(model, M.target_hyper(model, mx.array([[t]]), cache))[0, 0])
        mx.eval(lps[-1])
    return lps


def run_verify(model, prompt, cont, block=3):
    cache = model.make_cache()
    h = M.target_hyper(model, mx.array([prompt]), cache)
    lps = [lp(model, h[:, -1:])[0, 0]]
    mx.eval(lps, M.cache_arrays(cache))
    K.FLAGS["V"] = True
    feed = cont[:-1]
    i, r = 0, 0
    while i < len(feed):
        blk = feed[i:i + block]
        S = len(blk)
        out = lp(model, M.target_hyper(model, mx.array([blk]), cache))
        keep = min(S, 1 + r % block)
        M.commit(model, cache, keep, S)
        lps += [out[0, j] for j in range(keep)]
        mx.eval(lps[-keep:], M.cache_arrays(cache))
        i += keep
        r += 1
    K.FLAGS["V"] = False
    return lps


def main():
    model_dir = sys.argv[1]
    model, tok = qwen4_tok.load(model_dir)
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True), flush=True)
    ids = tok.encode((HERE / "prompt_text.txt").read_text())
    prompt, cont = ids[:256], ids[256:256 + 96]
    ref = run_single(model, prompt, cont, 1)
    out = {"noise_2chunk": compare(ref, run_single(model, prompt, cont, 2)),
           "verify_rollback": compare(ref, run_verify(model, prompt, cont))}
    for k, v in out.items():
        print(f"{k:16s} mean KL {v['mean_kl']:.5f}  max KL {v['max_kl']:.4f}  top-1 {v['top1']:.3f}")
    (HERE / "results" / "kl_check_mtp.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
