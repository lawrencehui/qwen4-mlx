"""Where the port's prefill time goes, measured by taking components OUT of a real prompt forward.

python prefill_profile.py MODEL_DIR [--ctx 2048] [--reps 4] [--cache-gb 2] [--out NAME] [--stages]

mlx-lm reads a prompt in chunks of 2048 tokens: one forward per chunk on a growing cache, evaluating only the
cache states (no logits, so no lm_head, and the last layer's MoE block is never computed). This times exactly
that: one forward of --ctx tokens from an empty cache, graph build included, evaluating every cache array. As in
knockout_profile.py, one component at a time is replaced by a constant of the right shape (no kernel, no weights
read) and a sum over each of its inputs is evaluated with the caches, so the rest of the forward stays intact
without holding those inputs in memory. The time that disappears is that component's cost. Components:

  gdn      the 30 Gated DeltaNet blocks (in-proj matmul, conv, the recurrence over the tokens, out-proj)
  attn     the 10 attention blocks
  mix      the GatedResidual mixers (2 per layer)
  moe      the MoE blocks whole (router, 8 experts per token, shared expert, weighted sum)
  experts  inside the MoE block: the SwitchGLU alone (sort by expert, gather_qmm x 2, SwiGLU, unsort)
  shared   inside the MoE block: the shared expert alone
  router   inside the MoE block: logits + top-8 + softmax (the experts then get a fixed spread of 8 per token)
           What is left of "moe" after these three is the weighted sum over the 8 expert outputs and the gate.
  inject   the two injects per layer
  ple      the PLE layer

Every decode stage is patched, but a prompt forward runs none of the decode kernels (they take one token, or up
to 16 in MTP verify): it is stock mlx-lm plus stage F's fused matmuls and stage C's compiled chains. --stages
also turns on the prefill stages Y and Q (qwen4_prefill.py), to see what is left with them. Each rep draws
one nonce prompt and runs every configuration on it in a rotated order; the first rep is dropped.

mlx's buffer cache is capped (--cache-gb, default 2). Uncapped it grew to 18 GB on top of 34 GB of weights, the
machine swapped, and 2048-token forwards took 7 to 70 s instead of 3.2 s (results/prefill_profile_2048_swapping.log).
The spread of the baseline runs is printed: if it is wide, the run is not usable.
Writes results/<NAME>.json (default prefill_profile_<ctx>).
"""
import argparse, json, pathlib, random, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402
from knockout_profile import EXTRA, KO, const  # noqa: E402

L, MOE = K.L, K.MOE
PARTS = ["gdn", "attn", "mix", "moe", "inject", "ple"]
INSIDE = ["experts", "shared", "router"]  # parts of "moe": reported, not added to the sum of single knockouts
_fixed = {}


def knock(name, orig, stub):
    """knockout_profile.knock, but a sum over each input is kept instead of the input itself: at 2048 tokens the
    inputs of one component are gigabytes, and holding them changes what is being timed."""
    def f(*a, **k):
        if name not in KO:
            return orig(*a, **k)
        EXTRA.extend(v.sum() for v in list(a) + list(k.values()) if isinstance(v, mx.array))
        return stub(*a, **k)
    return f


def fixed_route(moe, x):
    """Stand-in for the router: every token gets 8 different experts, spread over all of them, equal weights."""
    S, k, E = x.shape[1], moe.top_k, moe.gate.weight.shape[0]
    if (S, k, E) not in _fixed:
        idx = ((mx.arange(S)[:, None] * 7 + mx.arange(k)[None, :] * 31) % E).astype(mx.uint32)[None]
        w = mx.full((1, S, k), 1.0 / k, dtype=mx.float32)
        mx.eval(idx, w)
        _fixed[(S, k, E)] = (idx, w)
    return _fixed[(S, k, E)]


def install():
    def gr(self, hyper):
        mixed = const((*hyper.shape[:-1], self.d))
        return (mixed, const((*hyper.shape[:-1], self.hc))) if self.use_combine else mixed

    L.GatedDeltaNet.__call__ = knock("gdn", L.GatedDeltaNet.__call__, lambda self, x, mask=None, cache=None: const(x.shape))
    L.Attention.__call__ = knock("attn", L.Attention.__call__, lambda self, x, mask=None, cache=None: const(x.shape))
    L.GatedResidual.__call__ = knock("mix", L.GatedResidual.__call__, gr)
    L.PLELayer.__call__ = knock("ple", L.PLELayer.__call__, lambda self, hidden, ids, cache=None, *, mask=None: const(hidden.shape))
    L.SparseMoeBlock.__call__ = knock("moe", L.SparseMoeBlock.__call__, lambda self, x: const(x.shape))
    MOE.SwitchGLU.__call__ = knock("experts", MOE.SwitchGLU.__call__,
                                   lambda self, x, indices: const((*indices.shape, x.shape[-1])))
    K._shared = knock("shared", K._shared, lambda se, x: const(x.shape))
    K._route = knock("router", K._route, fixed_route)
    L._inject = knock("inject", L._inject, lambda h, x, inject: h)


def forward(model, ids):
    """Seconds for one prompt forward of len(ids) tokens from an empty cache, as mlx-lm's prefill does it."""
    cache = model.make_cache()
    EXTRA.clear()
    t = time.perf_counter()
    model(mx.array(ids)[None], cache=cache)  # the logits stay lazy: prefill never evaluates them
    mx.eval(M.cache_arrays(cache), list(EXTRA))
    dt = time.perf_counter() - t
    EXTRA.clear()
    return dt  # mlx's buffer cache is left warm, as between the chunks of a real prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--cache-gb", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--extra", nargs="*", default=[], help="more configurations, each a + list such as moe+gdn")
    ap.add_argument("--stages", action="store_true", help="with the prefill stages Y and Q on")
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                  Y=a.stages, Q=a.stages), flush=True)
    K.FLAGS["V"] = False
    mx.set_cache_limit(int(a.cache_gb * (1 << 30)))
    install()
    cfgs = ([("none", set())] + [(p, {p}) for p in PARTS + INSIDE] + [(e, set(e.split("+"))) for e in a.extra]
            + [("all", set(PARTS))])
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
            s = forward(model, ids)
            if rep:
                res[name].append(s * 1e3)
        if rep:
            print(f"rep {rep}: " + "  ".join(f"{c} {res[c][-1]:.0f}" for c, _ in cfgs), flush=True)
    KO.clear()
    base = statistics.median(res["none"])
    out = {"ctx": a.ctx, "reps": a.reps, "cache_gb": a.cache_gb, "forward_ms": base, "baseline_runs_ms": res["none"],
           "tok_per_s": a.ctx / base * 1e3, "peak_mem_gb": mx.get_peak_memory() / 1e9, "configs": {}}
    print(f"\nfull forward of {a.ctx} tokens: {base:.0f} ms ({a.ctx / base * 1e3:.0f} tok/s, "
          f"{base / a.ctx * 1e3:.0f} us per token); baseline runs {min(res['none']):.0f} to {max(res['none']):.0f} ms; "
          f"peak memory {mx.get_peak_memory() / 1e9:.1f} GB")
    tot = 0.0
    for name, ko in cfgs[1:]:
        m = statistics.median(res[name])
        out["configs"][name] = {"ms_without": m, "saved_ms": base - m, "runs": res[name]}
        if name in PARTS:
            tot += base - m
        print(f"  without {name:10s} {m:7.0f} ms   saves {base - m:6.0f} ms ({100 * (base - m) / base:4.1f}% of the forward)")
    rest = statistics.median(res["all"])
    out["sum_of_single_knockouts_ms"] = tot
    print(f"single knockouts ({', '.join(PARTS)}) add up to {tot:.0f} ms; knocking all out at once saves "
          f"{base - rest:.0f} ms and leaves {rest:.0f} ms")
    (HERE / "results" / f"{a.out or f'prefill_profile_{a.ctx}'}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
