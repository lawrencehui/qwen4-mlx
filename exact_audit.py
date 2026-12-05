"""Which stages of the port give the bits of unpatched mlx-lm on the real model, and which do not.

python exact_audit.py MODEL_DIR [--ctx 300 2048] [--steps 48] [--chunks 2 3 5 8 16 17 40 100 300] [--out NAME]

The tiny-model tests compare a few thousand elements; a kernel that differs from stock in a few elements per
million passes them (stage B's combine did, until 2026-12-05). Here the whole model is the test: any element that
differs anywhere changes the logits and the cache states that follow, so "bitwise equal logits and cache states"
over a prompt and a run of decode steps covers every kernel on 1e8 to 1e9 elements.

Pass 1, before patch(): the unpatched model (mlx-lm as vendored) on
  prefill   a prompt of each --ctx length in chunks of 2048 tokens: last logits and every cache state
  decode    --steps teacher-forced single tokens from the first prompt's cache: logits of every step, final cache
  chunks    from that cache, one forward of m tokens for each m in --chunks: last logits and the cache states
Pass 2, after patch() with every stage: the same with the run-time flags set per configuration. Stages F and C
cannot be switched off once applied, so the first configuration ("FC") is the patched model with every
switchable stage off, and each further one adds stages to it. Decode and chunks always start from the UNPATCHED
prompt cache, so a stage that only changes prefill does not hide the decode stages behind it.

Every configuration is compared with the unpatched model (the claim that matters) and with "FC" (which stage
moved the bits). Prints one line per configuration and writes results/<NAME>.json (default exact_audit).
"""
import argparse, json, pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402
from mlx_lm.models.cache import ArraysCache  # noqa: E402

RUNTIME = "RIABGMPEXSDVYQHTKUZ"


def snap(cache):
    out = []
    for c in cache:
        if isinstance(c, ArraysCache):
            out.append(("a", [None if a is None else mx.array(a) for a in c.cache]))
        else:
            out.append(("k", [(None if k.keys is None else mx.array(k.keys),
                               None if k.values is None else mx.array(k.values), k.offset) for k in c.caches]))
    mx.eval([a for kind, s in out for a in (s if kind == "a" else [x for t in s for x in t[:2]]) if a is not None])
    return out


def restore(model, s):
    """A fresh cache holding copies of a snapshot (the KV buffers are written in place, so never the same handle)."""
    cache = model.make_cache()
    for c, (kind, st) in zip(cache, s, strict=True):
        if kind == "a":
            c.cache = [None if a is None else mx.array(a) for a in st]
        else:
            for k, (keys, values, offset) in zip(c.caches, st, strict=True):
                k.keys = None if keys is None else mx.array(keys)
                k.values = None if values is None else mx.array(values)
                k.offset = offset
    return cache


def states(cache):
    out = [a.astype(mx.float32) for a in M.cache_arrays(cache)]
    mx.eval(out)
    return out


def last(logits):
    o = logits[0, -1].astype(mx.float32)
    mx.eval(o)
    return o


def measure(model, prompts, cont, steps, chunks, base_snap=None):
    """-> (results, snapshot of the first prompt's cache). results: name -> list of float32 arrays."""
    res = {}
    first = None
    for ids in prompts:
        cache = model.make_cache()
        for i in range(0, len(ids), 2048):
            lg = model(mx.array(ids[i:i + 2048])[None], cache=cache)
            mx.eval(M.cache_arrays(cache))
        res[f"prefill {len(ids)}"] = [last(lg)] + states(cache)
        if first is None:
            first = snap(cache)
        del cache
        mx.clear_cache()
    start = base_snap if base_snap is not None else first
    cache = restore(model, start)
    outs = []
    for t in cont[:steps]:
        outs.append(last(model(mx.array([[t]]), cache=cache)))
        mx.eval(M.cache_arrays(cache))
    res["decode"] = outs + states(cache)
    for m in chunks:
        cache = restore(model, start)
        lg = model(mx.array(cont[:m])[None], cache=cache)
        res[f"chunk {m}"] = [last(lg)] + states(cache)
    return res, first


def compare(got, ref):
    """-> per test: (arrays that differ, arrays, largest abs difference of the first array list entry that differs)."""
    out = {}
    for name, arrs in got.items():
        bad, worst = 0, 0.0
        for x, y in zip(arrs, ref[name], strict=True):
            if x.shape != y.shape or not mx.array_equal(x, y).item():
                bad += 1
                if x.shape == y.shape:
                    worst = max(worst, float(mx.abs(x - y).max().item()))
        out[name] = (bad, len(arrs), worst)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, nargs="*", default=[300, 2048])
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--chunks", type=int, nargs="*", default=[2, 3, 5, 8, 16, 17, 40, 100, 300])
    ap.add_argument("--configs", nargs="*", default=None, help="letter sets added to FC, '-' for FC itself")
    ap.add_argument("--base", default="FC", help="the one-way stages to apply: letters of F and C, or -")
    ap.add_argument("--out", default="exact_audit")
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_cache_limit(2 << 30)
    ids = tok.encode((HERE / "prompt_text.txt").read_text())
    while len(ids) < max(a.ctx) + a.steps + max(a.chunks + [0]):
        ids = ids + ids
    prompts = [ids[:c] for c in a.ctx]
    cont = ids[a.ctx[0]:a.ctx[0] + max(a.steps, max(a.chunks + [0]))]
    stock, base = measure(model, prompts, cont, a.steps, a.chunks)
    print(f"unpatched pass done: {', '.join(stock)}", flush=True)

    import qwen4_kernels as K
    done = K.patch(model, F="F" in a.base, R=True, C="C" in a.base, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                   S=True, D=True, Y=True, Q=True, H=True, T=True, K=True, U=True, Z=True)
    print(done, flush=True)
    have = {k: bool(done.get(k, True)) for k in RUNTIME}
    exact = "RIABGPXQHTKUZ"
    configs = a.configs or (["-"] + list("RIABGPX") + ["XS", "XD", "ABGPXV"] + list("QHTKU") + [exact, exact + "V",
                            exact + "SD", "M", "E", "Y"])
    out = {"patch": {k: (v if isinstance(v, (bool, int)) else str(v)) for k, v in done.items()}, "configs": {}}
    fc = None
    for name in configs:
        on = set(name.replace("-", ""))
        assert on <= set(RUNTIME), name
        for k in RUNTIME:
            K.FLAGS[k] = (k in on) and have[k]
        got, _ = measure(model, prompts, cont, a.steps, a.chunks, base_snap=base)
        if fc is None:
            fc = got
        vs_stock, vs_fc = compare(got, stock), compare(got, fc)
        row = {}
        cells = []
        for test in got:
            (b1, n, w1), (b2, _, w2) = vs_stock[test], vs_fc[test]
            row[test] = {"arrays": n, "differ_vs_unpatched": b1, "max_abs_vs_unpatched": w1,
                         "differ_vs_FC": b2, "max_abs_vs_FC": w2}
            cells.append(f"{test}: {'same' if not b1 else f'{b1}/{n} differ'} | {'same' if not b2 else f'{b2}/{n}'}")
        out["configs"]["FC" + ("+" + name if on else "")] = row
        print(f"FC{'+' + name if on else '':14s} (vs unpatched | vs FC)  " + "   ".join(cells), flush=True)
        (HERE / "results" / f"{a.out}.json").write_text(json.dumps(out, indent=2))
        mx.clear_cache()
    for k in RUNTIME:
        K.FLAGS[k] = have[k]


if __name__ == "__main__":
    main()
