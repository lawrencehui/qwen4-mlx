"""Where a real decode step's time goes, measured by taking components OUT of the real chain.

python knockout_profile.py MODEL_DIR [--ctx 512] [--gen 128] [--reps 4] [--out NAME]

glue_profile.py times each component alone, in its own mx.eval, 40 layers at once with no dependencies between
them. That counts one synchronous eval per component (about 0.4 ms each on this machine) and lets independent
kernels overlap, so its parts do not add up to the step. Here the real decode loop runs with one component
replaced by a constant of the right shape (no kernel, no weights read), and the step time that disappears is
that component's cost inside the chain. MLX is lazy, so a constant would also prune everything that only fed the
removed component; to keep the rest of the step intact, the removed component's inputs are evaluated together
with the token (the decode loop here is generate_step's: build the next step, async_eval, then read the token).
Components:

  head     lm_head (the logits become zeros; the sampler still runs)
  gdn      the 30 Gated DeltaNet blocks      attn    the 10 attention blocks
  mix      the 81 GatedResidual mixers       moe     the 40 MoE blocks (router, experts, shared expert, combine)
  inject   the 40 attention-side injects     ple     the PLE layers
  all      every one of the above: what is left is the loop itself (embedding, sampler, Python, sync)

Every stage is patched. Each rep draws one nonce prompt and runs every configuration on it in a rotated order;
the first rep is dropped. Knocked-out runs decode garbage, which does not matter for timing: no kernel here
has data-dependent cost. Writes results/<NAME>.json (default knockout_profile).
"""
import argparse, json, pathlib, random, statistics, sys, time

import mlx.core as mx
import mlx.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_tok  # noqa: E402

L = K.L
KO = set()
EXTRA = []  # inputs of knocked-out components in the step being built: evaluated with the token
_consts = {}


def const(shape, dtype=mx.bfloat16):
    key = (tuple(shape), dtype)
    if key not in _consts:
        mx.random.seed(len(_consts))
        a = (mx.random.normal(shape) * 0.1).astype(dtype)
        mx.eval(a)
        _consts[key] = a
    return _consts[key]


def knock(name, orig, stub):
    def f(*a, **k):
        if name not in KO:
            return orig(*a, **k)
        EXTRA.extend(v for v in list(a) + list(k.values()) if isinstance(v, mx.array))
        return stub(*a, **k)
    return f


class Head(nn.Module):
    def __init__(self, head, vocab):
        super().__init__()
        self._head, self._vocab = [head], vocab

    def __call__(self, x):
        if "head" not in KO:
            return self._head[0](x)
        EXTRA.append(x)
        return const((*x.shape[:-1], self._vocab))


def decode(model, ids, gen):
    """ms per token over gen tokens after the first; the loop of mlx_lm's generate_step with a greedy sampler."""
    cache = model.make_cache()

    def step(y):
        EXTRA.clear()
        logits = model(y[None], cache=cache)[:, -1, :]
        logprobs = logits - mx.logsumexp(logits, keepdims=True)
        return mx.argmax(logprobs, axis=-1), list(EXTRA)

    y, ex = step(mx.array(ids))
    mx.async_eval(y, *ex)
    first, n = None, 0
    while n < gen:
        ny, nex = step(y)
        mx.async_eval(ny, *nex)
        mx.eval(y, *ex)  # the whole previous step, not only its token: with the head out the token is a constant
        y.item()
        if first is None:
            first = time.perf_counter()
        n += 1
        y, ex = ny, nex
    return (time.perf_counter() - first) / (n - 1) * 1e3


def install(model):
    def gr(self, hyper):
        mixed = const((*hyper.shape[:-1], self.d))
        return (mixed, const((*hyper.shape[:-1], self.hc))) if self.use_combine else mixed

    L.GatedDeltaNet.__call__ = knock("gdn", L.GatedDeltaNet.__call__, lambda self, x, mask=None, cache=None: const(x.shape))
    L.Attention.__call__ = knock("attn", L.Attention.__call__, lambda self, x, mask=None, cache=None: const(x.shape))
    L.GatedResidual.__call__ = knock("mix", L.GatedResidual.__call__, gr)
    L.PLELayer.__call__ = knock("ple", L.PLELayer.__call__, lambda self, hidden, ids, cache=None, *, mask=None: const(hidden.shape))
    K._moe_inject = knock("moe", K._moe_inject, lambda moe, x, h, inject: h)
    L._inject = knock("inject", L._inject, lambda h, x, inject: h)
    model.lm_head = Head(model.lm_head, model.lm_head.weight.shape[0])


PARTS = ["head", "gdn", "attn", "mix", "moe", "inject", "ple"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--out", default="knockout_profile")
    ap.add_argument("--extra", nargs="*", default=[], help="more configurations, each a + list such as moe+mix")
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                  S=True, D=True), flush=True)
    K.FLAGS["V"] = False
    install(model)
    cfgs = [("none", set())] + [(p, {p}) for p in PARTS] + [(e, set(e.split("+"))) for e in a.extra] + [("all", set(PARTS))]
    text = (HERE / "prompt_text.txt").read_text()
    random.seed(1234)
    res = {c: [] for c, _ in cfgs}
    for rep in range(a.reps + 1):
        ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
        while len(ids) < a.ctx:
            ids = ids + ids
        ids = ids[:a.ctx]
        order = cfgs[rep % len(cfgs):] + cfgs[:rep % len(cfgs)]
        for name, ko in order:
            KO.clear()
            KO.update(ko)
            ms = decode(model, ids, a.gen)
            if rep:
                res[name].append(ms)
        if rep:
            print(f"rep {rep}: " + "  ".join(f"{c} {res[c][-1]:.2f}" for c, _ in cfgs), flush=True)
    KO.clear()
    base = statistics.median(res["none"])
    out = {"ctx": a.ctx, "gen": a.gen, "reps": a.reps, "step_ms": base, "configs": {}}
    print(f"\nfull step {base:.2f} ms ({1e3 / base:.1f} tok/s)")
    tot = 0.0
    for name, ko in cfgs[1:]:
        m = statistics.median(res[name])
        out["configs"][name] = {"step_ms_without": m, "saved_ms": base - m, "runs": res[name]}
        if name in PARTS:
            tot += base - m
        print(f"  without {name:10s} {m:6.2f} ms   saves {base - m:5.2f} ms ({100 * (base - m) / base:4.1f}% of the step)")
    rest = statistics.median(res["all"])
    out["sum_of_single_knockouts_ms"] = tot
    print(f"single knockouts add up to {tot:.2f} ms; knocking all out at once saves {base - rest:.2f} ms and leaves {rest:.2f} ms")
    (HERE / "results" / f"{a.out}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
