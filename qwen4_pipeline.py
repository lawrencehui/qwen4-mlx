"""Qwen4-35B-A3B across several Macs as a layer pipeline, as a patch over mlx-lm's qwen4_exp.

Each Mac holds a run of layers and passes the hyper-connection streams to the next Mac (mlx.launch with the jaccl
backend over RDMA on Thunderbolt, or ring over TCP). Rank r runs the layers after those of ranks r+1 ... n-1, as
mlx_lm's PipelineMixin splits them, so the last rank holds layer 1's n-gram tables (about 10 GB of the checkpoint).

    import qwen4_pipeline
    model, tok = qwen4_pipeline.load(model_dir, profile="fast", split=[20, 20])   # under mlx.launch

The kernels (qwen4_kernels) patch the layers, not the model's forward, so the stock, exact and fast profiles all
run per stage. MTP does not: qwen4_mtp walks every layer itself and needs the whole model in one process.
"""
import json
import pathlib
import re

import mlx.core as mx

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp import checkpoint as CK
from mlx_lm.models.qwen4_exp import model as QM

# Layers per rank (rank 0 first); None splits evenly, the low ranks taking the extra layers.
SPLIT = None
# Whether the checkpoint stores the norms as w for a 1 + w scale, decided from all of its keys. A stage without
# layer 1 lacks the n-gram keys that checkpoint.sanitize tells the formats apart by.
FOLD = None


def _pipeline_layers(self):
    return self.layers[getattr(self, "start_idx", 0) : getattr(self, "end_idx", None)]


def _pipeline(self, group, split=None):
    split = split or SPLIT
    self.pipeline_rank, self.pipeline_size = group.rank(), group.size()
    n = len(self.layers)
    if split is None:
        base, extra = divmod(n, self.pipeline_size)
        split = [base + (1 if r < extra else 0) for r in range(self.pipeline_size)]
    if len(split) != self.pipeline_size or any(s <= 0 for s in split) or sum(split) != n:
        raise ValueError(f"split {split} must have {self.pipeline_size} positive entries summing to {n} layers")
    self.start_idx = sum(split[self.pipeline_rank + 1 :])
    self.end_idx = self.start_idx + split[self.pipeline_rank]
    self.layers = self.layers[: self.end_idx]
    # Keep the layer numbers, so the checkpoint keys still match.
    self.layers[: self.start_idx] = [None] * self.start_idx


def _call(self, ids, cache=None, input_embeddings=None):
    h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
    layers = self.pipeline_layers
    rank, size = getattr(self, "pipeline_rank", 0), getattr(self, "pipeline_size", 1)
    if cache is None:
        cache = [None] * len(layers)

    # Each kind of layer shares the mask of this stage's first layer of that kind.
    types = [l.layer_type for l in layers]
    mask = conv_mask = None
    if "full_attention" in types:
        c = cache[types.index("full_attention")]
        mask = create_attention_mask(h, cache=c[0] if c is not None else None)
    if "linear_attention" in types:
        # The deltanet and PLE must skip the padding.
        conv_mask = create_ssm_mask(h, cache=cache[types.index("linear_attention")])

    h = mx.tile(h, (1, 1, self.hc))
    if rank < size - 1:
        h = mx.distributed.recv_like(h, rank + 1)
    for layer, c in zip(layers, cache, strict=True):
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
    if rank != 0:
        h = mx.distributed.send(h, (rank - 1) % size)
        # Keep the send in the graph through this stage's cache.
        last = cache[-1]
        if last is not None:
            inner = last[0] if isinstance(last, CacheList) else last
            if isinstance(inner, KVCache):
                inner.keys = mx.depends(inner.keys, h)
            else:
                inner[0] = mx.depends(inner[0], h)
    if size > 1:
        # Rank 0 ran the last layer: every rank takes its streams.
        h = mx.distributed.all_gather(h)[: h.shape[0]]
    return self.hyper_connection_mixer(h)


def _fold_rule(keys):
    # checkpoint.sanitize's own test, over a set of keys.
    return any(
        k.startswith("model.language_model.")
        or (k.startswith("language_model.") and ".ngram_embedding.shards." in k)
        for k in keys
    )


_orig_sanitize = CK.sanitize


def _sanitize(model, weights):
    out = _orig_sanitize(model, weights)
    seen = _fold_rule(weights)
    if FOLD is None or FOLD == seen:
        return out
    step = 1.0 if FOLD else -1.0
    return {k: (v + step if k.endswith(CK._FOLD_ONE) else v) for k, v in out.items()}


def enable():
    """Give qwen4_exp a pipeline. A model that is never pipelined runs as before (one stage of all its layers)."""
    QM.Qwen4ExpModel.pipeline_layers = property(_pipeline_layers)
    QM.Qwen4ExpModel.pipeline = _pipeline
    QM.Qwen4ExpModel.__call__ = _call
    # Callers (make_cache, generate, the kernels) see this stage's layers only.
    QM.Model.layers = property(lambda self: self.model.pipeline_layers)
    CK.sanitize = _sanitize


def stage_files(model_dir, rank, split):
    """The safetensors files rank `rank` needs: its layers and the shared weights (not MTP or vision)."""
    index = json.loads((pathlib.Path(model_dir) / "model.safetensors.index.json").read_text())["weight_map"]
    start = sum(split[rank + 1 :])
    end = start + split[rank]
    files = set()
    for k, f in index.items():
        if "mtp" in k or "visual" in k or "vision" in k:
            continue
        m = re.search(r"(?:^|\.)layers\.(\d+)\.", k)
        if m is None or start <= int(m.group(1)) < end:
            files.add(f)
    return sorted(files)


def load(model, profile="fast", split=None, group=None, revision=None, wired=True):
    """(model, tokenizer) for this rank's stage. `model` is a local directory or a Hugging Face repo id; from the
    Hub only this stage's weight files are downloaded. Run under mlx.launch."""
    global SPLIT, FOLD
    import qwen4_tok
    from mlx_lm.utils import sharded_load

    from qwen4_mlx import DEFAULT_MODEL, DEFAULT_REVISION, patch

    enable()
    group = group or mx.distributed.init()
    n = group.size()
    d = pathlib.Path(model).expanduser()
    if not d.is_dir():
        from huggingface_hub import snapshot_download

        repo, _, rev = model.partition("@")
        rev = rev or revision or (DEFAULT_REVISION if repo == DEFAULT_MODEL else None)
        small = ["*.json", "*.py", "tiktoken.model", "*.jinja", "*.txt"]
        d = pathlib.Path(snapshot_download(repo, revision=rev, allow_patterns=small))
    with open(d / "config.json") as f:
        cfg = json.load(f)
    layers = cfg.get("text_config", cfg)["num_hidden_layers"]
    if split is None:
        base, extra = divmod(layers, n)
        split = [base + (1 if r < extra else 0) for r in range(n)]
    SPLIT = list(split)
    if not pathlib.Path(model).expanduser().is_dir():
        snapshot_download(repo, revision=rev, allow_patterns=stage_files(d, group.rank(), SPLIT))
    index = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    FOLD = _fold_rule(index)

    m, _ = sharded_load(d, group, None, tokenizer_config={"trust_remote_code": False})
    if profile != "stock":
        patch(m, profile, wired)
    elif wired:
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    # The kernels' self-tests take longer on a stage with more layers. Start together: a stage that waits for its
    # input inside a GPU command buffer for too long fails with a GPU timeout.
    mx.eval(mx.distributed.all_sum(mx.array(1.0), stream=mx.cpu, group=group))
    return m, qwen4_tok.Tok(d)
