"""Write a model folder holding only what one pipeline stage needs (for a Mac short of disk: 11 GB for layers 20-39,
where qwen4_pipeline.load would download the four whole files those layers share, about 20 GB).

usage: pipeline_extract.py <src model dir> <dst dir> <first layer> <end layer>
Keeps the shared weights and layers [first, end); drops MTP and vision, which
the qwen4_exp sanitize drops anyway. The full index.json is kept, since
sharded_load checks it covers every layer; load_model only reads the
safetensors files present in the folder.
"""

import json
import re
import shutil
import sys
from pathlib import Path

import mlx.core as mx

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
first, end = int(sys.argv[3]), int(sys.argv[4])
dst.mkdir(parents=True, exist_ok=True)

for f in src.iterdir():
    if f.suffix != ".safetensors":
        shutil.copy(f.resolve(), dst / f.name)

index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
keep = {}
for key, fname in index.items():
    if "mtp" in key or "visual" in key or "vision" in key:
        continue
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
    if m is None or first <= int(m.group(1)) < end:
        keep.setdefault(fname, []).append(key)

out = {}
for fname, keys in sorted(keep.items()):
    arrays = mx.load(str(src / fname))
    for k in keys:
        out[k] = arrays[k]
    print(f"{fname}: {len(keys)} tensors", flush=True)

mx.save_safetensors(str(dst / "model-stage.safetensors"), out, metadata={"format": "mlx"})
size = (dst / "model-stage.safetensors").stat().st_size / 1e9
print(f"wrote {len(out)} tensors, {size:.2f} GB to {dst}")
