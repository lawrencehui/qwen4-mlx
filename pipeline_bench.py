"""Qwen4 as a layer pipeline across Macs: greedy check text, then prefill and decode rates. Run under mlx.launch:

    mlx.launch --backend jaccl --hostfile hosts.json --cwd <dir> --env PYTHONPATH=. \\
        python pipeline_bench.py --model <dir or repo> --profile fast --prompt-tokens 512 4096

One process (no mlx.launch) runs the whole model, for the one-Mac baseline. Use the long option names: mlx.launch
takes -p as its own port option.
"""
import argparse
import json
import random
import time

import mlx.core as mx

import qwen4_pipeline
from qwen4_mlx import data_path
from qwen4_mlx.cli import _timed, machine

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--profile", choices=["stock", "exact", "fast"], default="fast")
ap.add_argument("--split", default=None, help="layers per rank, rank 0 first, e.g. 20,20")
ap.add_argument("--prompt-tokens", type=int, nargs="+", default=[512, 4096])
ap.add_argument("--gen-tokens", type=int, default=128)
ap.add_argument("--runs", type=int, default=2)
ap.add_argument("--out", default=None)
a = ap.parse_args()

group = mx.distributed.init()
rank, size = group.rank(), group.size()
split = [int(x) for x in a.split.split(",")] if a.split else None
t0 = time.perf_counter()
model, tok = qwen4_pipeline.load(a.model, profile=a.profile, split=split, group=group)
inner = model.model
print(f"rank {rank}/{size} {machine()['chip']}: layers {getattr(inner, 'start_idx', 0)}.."
      f"{getattr(inner, 'end_idx', None) or len(inner.layers)}, loaded in {time.perf_counter() - t0:.1f}s", flush=True)

from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

if a.profile != "stock":
    import qwen4_kernels as K

    K.FLAGS["V"] = False


def run(ids, gen):
    return _timed(generate_step(mx.array(ids), model, max_tokens=gen, sampler=make_sampler(0.0)), len(ids))


check = run(tok.encode("The three primary colours are"), 40)
if rank == 0:
    print("CHECK:", repr(tok.decode(check["tokens"])), flush=True)

random.seed(20261207)
text = data_path("prompt_public.txt").read_text()
rows = []
for n in a.prompt_tokens:
    for i in range(a.runs + 1):  # the first run of each size warms up
        ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
        while len(ids) < n:
            ids = ids + ids
        r = run(ids[:n], a.gen_tokens)
        if i:
            r.pop("tokens")
            rows.append({"prompt_tokens": n, "run": i, **r})
            print(f"rank {rank} prompt {n} run {i}: prefill {r['prefill_tps']:.1f} tok/s, "
                  f"decode {r['decode_tps']:.1f} tok/s, peak {r['peak_mem_gb']:.2f} GB", flush=True)

if a.out and rank == 0:
    info = {"ranks": size, "profile": a.profile, "split": qwen4_pipeline.SPLIT, "machine": machine()}
    with open(a.out, "w") as f:
        json.dump({"info": info, "rows": rows}, f, indent=1)
