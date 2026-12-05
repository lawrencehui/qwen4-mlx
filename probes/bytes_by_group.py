"""Bytes of weights a decode step reads, by group, from the safetensors headers (no GPU, nothing loaded)."""
import glob, json, re, struct, sys, collections
d = sys.argv[1]
hdr = {}
for f in sorted(glob.glob(d + "/*.safetensors")):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr.update({k: v for k, v in json.loads(fh.read(n)).items() if k != "__metadata__"})
def nbytes(v):
    a, b = v["data_offsets"]
    return b - a
groups = collections.defaultdict(lambda: [0, 0, set()])
def grp(k):
    if "mtp" in k: return None
    if "vision_tower" in k: return "vision_tower"  # not read in text decode
    if "switch_mlp" in k: return "experts(8/256)"
    if "shared_expert_gate" in k: return "shared_gate"
    if "shared_expert" in k: return "shared"
    if re.search(r"mlp\.gate\.", k): return "router"
    if "linear_attn" in k: return "gdn"
    if "self_attn" in k: return "attention"
    if "hyper_connection" in k: return "mixers"
    if "ple" in k: return "ple"
    if "lm_head" in k: return "lm_head"
    if "embed" in k: return "embed"
    return "other"
for k, v in hdr.items():
    g = grp(k)
    if g is None: continue
    b = nbytes(v)
    if g.startswith("experts"): b = b * 8 / 256
    groups[g][0] += b
    groups[g][1] += 1
    groups[g][2].add(re.sub(r"\.\d+\.", ".N.", k) + " " + str(v["shape"]) + " " + v["dtype"])
tot = 0
for g, (b, n, names) in sorted(groups.items(), key=lambda x: -x[1][0]):
    print(f"{g:16s} {b/1e6:9.1f} MB  {n} tensors")
    if g not in ("embed", "ple", "vision_tower"): tot += b
    for nm in sorted(names)[:14]: print("     ", nm)
print("total read per token (excl. embed and ple tables, of which a step reads a few rows, and the vision tower):",
      tot/1e6, "MB")
