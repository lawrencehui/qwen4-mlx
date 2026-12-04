"""Where a Qwen4-35B-A3B batch-1 decode step goes, in stock mlx_lm (qwen4_exp).

python profile_step.py MODEL_DIR [--patch MODULE]   (MODULE.patch(model) is applied first, e.g. qwen4_kernels)

1. Kernel-launching primitives per decode step, by type and by module scope, from mx.export_to_dot of one lazily
   built decode step (outputs: logits + every updated cache array). View-only primitives are not counted.
2. Decode step time: median of 30 synchronous steps (mx.eval each step), after 10 warm-up steps, at a 512-token
   context. Synchronous, so it is an upper bound on generate()'s pipelined step (which overlaps graph build).
3. Bytes a step must read: the quantized weights of everything except the unused experts and the n-gram table
   rows not hit. Gives the bandwidth floor at the measured copy bandwidth.
"""
import argparse, collections, importlib, json, pathlib, re, statistics, sys, time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import qwen4_tok

HERE = pathlib.Path(__file__).resolve().parent
VIEWS = {"Reshape", "Broadcast", "Slice", "Split", "Squeeze", "ExpandDims", "StopGradient", "Transpose", "AsStrided",
         "Depends", "BroadcastAxes", "Unflatten", "Flatten"}


def step_outputs(model, cache, tok):
    logits = model(mx.array([[tok]]), cache=cache)
    outs = [logits]
    for c in cache:
        outs += [a for a in c.state if isinstance(a, mx.array)] if not hasattr(c, "caches") else \
            [a for cc in c.caches for a in cc.state if isinstance(a, mx.array)]
    return outs


def flat_state(cache):
    out = []
    for c in cache:
        st = c.state
        stack = [st]
        while stack:
            s = stack.pop()
            if isinstance(s, mx.array):
                out.append(s)
            elif isinstance(s, (list, tuple)):
                stack.extend(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--patch", default=None)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()

    model, tok = qwen4_tok.load(a.model)
    if a.patch:
        sys.path.insert(0, str(HERE))
        print("patch:", importlib.import_module(a.patch).patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True), flush=True)
    ids = tok.encode((HERE / "prompt_text.txt").read_text())
    ids = (ids * 4)[: a.ctx + 64]

    # 1. primitive counts for one steady-state decode step
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[: a.ctx]]), cache=cache), flat_state(cache))
    mx.eval(model(mx.array([[ids[a.ctx]]]), cache=cache), flat_state(cache))
    logits = model(mx.array([[ids[a.ctx + 1]]]), cache=cache)
    dot = HERE / "results" / f"step_{a.tag}.dot"
    dot.parent.mkdir(exist_ok=True)
    mx.export_to_dot(str(dot), logits, *flat_state(cache))
    prims = collections.Counter(re.findall(r'label ="([^"]*)", shape=rectangle', dot.read_text()))
    kern = {k: v for k, v in prims.items() if k not in VIEWS}
    total = sum(kern.values())
    print(f"kernel-launching primitives per decode step: {total}")
    for k, v in sorted(kern.items(), key=lambda kv: -kv[1])[:30]:
        print(f"  {v:5d}  {k}")
    mx.eval(logits, flat_state(cache))

    # 2. synchronous step time
    pos = a.ctx + 2
    times = []
    for i in range(40):
        t = time.perf_counter()
        mx.eval(model(mx.array([[ids[pos % len(ids)]]]), cache=cache), flat_state(cache))
        times.append(time.perf_counter() - t)
        pos += 1
    st = statistics.median(times[10:])
    print(f"sync decode step: median {st*1e3:.2f} ms ({1/st:.1f} tok/s), min {min(times[10:])*1e3:.2f} ms")

    # 3. bytes per step
    a_ = model.args.text
    per = collections.Counter()
    for k, v in tree_flatten(model.parameters()):
        nb = v.nbytes
        if "switch_mlp" in k:
            nb = nb * a_.num_experts_per_tok / a_.num_experts
            per["experts (8 of 256)"] += nb
        elif "ngram_embedding" in k:
            per["ngram table (rows hit only, ~0)"] += 0
        elif "embed_tokens" in k:
            per["embed row (~0)"] += 0
        elif "lm_head" in k:
            per["lm_head"] += nb
        else:
            per["dense (attn, gdn, shared, router, hc, ple proj)"] += nb
    tot = sum(per.values())
    for k, v in per.items():
        print(f"  {v/1e9:6.3f} GB  {k}")
    print(f"bytes/step ~{tot/1e9:.3f} GB -> floor {tot/400e9*1e3:.2f} ms at 400 GB/s")
    out = {"tag": a.tag, "prims_total": total, "prims": kern, "sync_step_ms": st * 1e3,
           "bytes_per_step_gb": tot / 1e9, "bytes_split_gb": {k: v / 1e9 for k, v in per.items()}}
    (HERE / "results" / f"profile_{a.tag}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
