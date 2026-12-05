"""An additive time budget of one prompt forward: every component timed on its own, synchronously.

python probes/prefill_budget.py MODEL_DIR [--ctx 2048] [--reps 3] [--no-stages] [--no-h] [--no-t] [--no-wired] [--out NAME]

prefill_profile.py takes components out and reads the time that disappears; those numbers do not add up. Here
each component is wrapped: its array inputs are evaluated, then the call and an eval of everything it returns
are timed. Wrapped calls nest, so a line's "self" time is its own time less its wrapped children. A prompt chunk
keeps the GPU busy with large kernels, so waiting at every boundary costs little: the sum is printed next to the
normal forward (one eval at the end), and the difference is the price of the method.

Paths are caller/callee, for example gdn/qmm[12352x2048] or moe/experts. Writes results/<NAME>.json (default
prefill_budget_<ctx>).
"""
import argparse, collections, json, pathlib, random, statistics, sys, time

import mlx.core as mx
import mlx.nn as nn

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402

L, MOE = K.L, K.MOE
ON = [False]
STACK = []
T = collections.defaultdict(float)      # path -> inclusive seconds of the current forward
CHILD = collections.defaultdict(float)  # path -> seconds spent in wrapped children
N = collections.defaultdict(int)


def arrays(v, out):
    if isinstance(v, mx.array):
        out.append(v)
    elif isinstance(v, (list, tuple)):
        for u in v:
            arrays(u, out)
    elif isinstance(v, dict):
        for u in v.values():
            arrays(u, out)
    elif hasattr(v, "cache") and isinstance(getattr(v, "cache"), list):  # an ArraysCache: its states
        arrays([a for a in v.cache if a is not None], out)
    return out


def timed(name, fn, label=None):
    def f(*a, **k):
        if not ON[0]:
            return fn(*a, **k)
        nm = name + (label(*a, **k) if label else "")
        mx.eval(arrays([a, k], []))
        path = "/".join(STACK + [nm])
        STACK.append(nm)
        t = time.perf_counter()
        out = fn(*a, **k)
        mx.eval(arrays([out, a, k], []))  # the cache objects among the arguments were updated in place
        dt = time.perf_counter() - t
        STACK.pop()
        T[path] += dt
        N[path] += 1
        if STACK:
            CHILD["/".join(STACK)] += dt
        return out
    return f


def wshape(w, bits):
    return f"[{w.shape[0]}x{w.shape[1] * 32 // bits}]"


def install():
    L.PLELayer.__call__ = timed("ple", L.PLELayer.__call__)
    L.NGramEmbedding.__call__ = timed("embed", L.NGramEmbedding.__call__)
    L.GatedResidual.__call__ = timed("mix", L.GatedResidual.__call__)
    L.RMSNorm.__call__ = timed("rmsnorm", L.RMSNorm.__call__)
    L.RMSNormGated.__call__ = timed("normgated", L.RMSNormGated.__call__)
    L.GatedDeltaNet.__call__ = timed("gdn", L.GatedDeltaNet.__call__)
    L.Attention.__call__ = timed("attn", L.Attention.__call__)
    L.SparseMoeBlock.__call__ = timed("moe", L.SparseMoeBlock.__call__)
    MOE.SwitchGLU.__call__ = timed("experts", MOE.SwitchGLU.__call__)
    nn.Conv1d.__call__ = timed("conv1d", nn.Conv1d.__call__)
    ql = timed("qlin", nn.QuantizedLinear.__call__, lambda self, x: wshape(self.weight, self.bits))
    nn.QuantizedLinear.__call__ = ql
    K.QuantizedLinear.__call__ = timed("qlin", K.QuantizedLinear.__call__, lambda self, x: wshape(self.weight, self.bits))
    nn.Linear.__call__ = timed("lin", nn.Linear.__call__, lambda self, x: f"[{self.weight.shape[0]}x{self.weight.shape[1]}]")
    K._qmm = timed("qmm", K._qmm, lambda x, f: wshape(f["w"], f["bits"]))
    K._route = timed("route", K._route)
    K._shared = timed("shared", K._shared)
    K.normalize_qk = timed("normqk", K.normalize_qk)
    K.gated_delta_update = timed("recur", K.gated_delta_update)
    L._inject = timed("inject", L._inject)


def forward(model, ids, sync):
    cache = model.make_cache()
    ON[0] = sync
    t = time.perf_counter()
    model(mx.array(ids)[None], cache=cache)
    mx.eval(M.cache_arrays(cache))
    dt = time.perf_counter() - t
    ON[0] = False
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--no-stages", action="store_true", help="prefill stages Y and Q off")
    ap.add_argument("--no-h", action="store_true", help="prefill stage H (n-gram lookup kernel) off")
    ap.add_argument("--no-t", action="store_true", help="prefill stage T (recurrence layout) off")
    ap.add_argument("--no-wired", action="store_true",
                    help="leave mlx's wired limit at 0 (mlx_lm.stream_generate and the server set it; generate_step alone does not)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    st = not a.no_stages
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                  Y=st, Q=st, H=not a.no_h, T=not a.no_t, K=True), flush=True)
    K.FLAGS["V"] = False
    if not a.no_wired:
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_cache_limit(2 << 30)
    install()
    text = (HERE / "prompt_text.txt").read_text()
    random.seed(77)
    plain, synced, runs = [], [], []
    for rep in range(a.reps + 1):
        ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
        while len(ids) < a.ctx:
            ids = ids + ids
        ids = ids[:a.ctx]
        p = forward(model, ids, False)
        T.clear(); CHILD.clear(); N.clear()
        s = forward(model, ids, True)
        if rep:
            plain.append(p * 1e3)
            synced.append(s * 1e3)
            runs.append(({k: v * 1e3 for k, v in T.items()}, {k: v * 1e3 for k, v in CHILD.items()}, dict(N)))
            print(f"rep {rep}: plain {p * 1e3:.0f} ms, synchronous {s * 1e3:.0f} ms", flush=True)
    paths = sorted(runs[0][0])
    inc = {p: statistics.median(r[0].get(p, 0.0) for r in runs) for p in paths}
    own = {p: statistics.median(r[0].get(p, 0.0) - r[1].get(p, 0.0) for r in runs) for p in paths}
    cnt = runs[0][2]
    base, sy = statistics.median(plain), statistics.median(synced)
    top = sum(v for p, v in inc.items() if "/" not in p)
    print(f"\n{a.ctx} tokens, stages Y and Q {'on' if st else 'off'}, H {'off' if a.no_h else 'on'}, T {'off' if a.no_t else 'on'}, wired limit "
          f"{'off' if a.no_wired else 'on'}: plain forward {base:.0f} ms "
          f"({a.ctx / base * 1e3:.0f} tok/s), synchronous {sy:.0f} ms, wrapped top-level calls add up to {top:.0f} ms")
    print(f"{'path':46s} {'calls':>5s} {'total ms':>9s} {'self ms':>8s} {'ms/call':>8s} {'% of sync':>9s}")
    for p in paths:
        print(f"{p:46s} {cnt[p]:5d} {inc[p]:9.1f} {own[p]:8.1f} {inc[p] / cnt[p]:8.2f} {100 * inc[p] / sy:8.1f}%")
    leaf = collections.defaultdict(float)
    for p in paths:
        leaf[p.split("/")[-1].split("[")[0] + ("[" + p.split("[")[1] if "[" in p else "")] += own[p]
    print("\nself time by kind of call, largest first:")
    for k, v in sorted(leaf.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:8.1f} ms  {100 * v / sy:5.1f}%")
    out = {"ctx": a.ctx, "stages": st, "plain_ms": base, "sync_ms": sy, "top_level_sum_ms": top,
           "inclusive_ms": inc, "self_ms": own, "calls": cnt, "self_by_kind_ms": dict(leaf)}
    (HERE / "results" / f"{a.out or f'prefill_budget_{a.ctx}'}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
