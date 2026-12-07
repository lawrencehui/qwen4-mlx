"""qwen4-mlx: faster Qwen4-35B-A3B on Apple silicon, as a patch over mlx-lm.

    import qwen4_mlx
    model, tok = qwen4_mlx.load()                        # default checkpoint, fast profile
    model, tok = qwen4_mlx.load(profile="exact")         # output bit for bit stock mlx-lm's

The command line (`qwen4-mlx serve | generate | bench | info`) is in qwen4_mlx.cli.
"""
import importlib.resources
import pathlib

__version__ = "0.1.0"

DEFAULT_MODEL = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
# The revision every number in the README was measured on. mlx-community pushed b2ba2a3 ("Update MTP weights")
# on 2026-12-07; it is not measured yet, so the default stays pinned.
DEFAULT_REVISION = "1818a053e7a73515b84be7661dd628c4db7e375f"
STAGES = dict(F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
              Y=True, Q=True, H=True, T=True, K=True, Z=True)


def data_path(name):
    return pathlib.Path(str(importlib.resources.files(__package__) / "data" / name))


def chat_template():
    """Qwen4's Jinja chat template (from mlx-community/Qwen4-35B-A3B-4bit-text, Apache-2.0). The oQ4e checkpoint
    ships the Python encoder only, so mlx-lm's tokenizer for it has no template; this one is attached instead."""
    return data_path("chat_template.jinja").read_text()


def resolve(model, revision=None):
    """A local directory as is; a Hugging Face repo id is downloaded (or found in the cache). The default model is
    pinned to DEFAULT_REVISION; "repo@rev" picks another revision ("repo@main" for the latest)."""
    p = pathlib.Path(model).expanduser()
    if p.is_dir():
        return p
    if "@" in model:
        model, revision = model.split("@", 1)
    if revision is None and model == DEFAULT_MODEL:
        revision = DEFAULT_REVISION
    from huggingface_hub import snapshot_download
    return pathlib.Path(snapshot_download(model, revision=revision))


def patch(model, profile="fast", wired=True):
    """Apply the kernels to a model mlx-lm loaded. The fused projections and the prefill stages check themselves on
    the real weights and switch off if they disagree; the decode kernels do not (`qwen4-mlx bench` checks the exact
    profile's tokens against stock). The patch is one-way: stock mlx-lm is gone from this process after it."""
    import mlx.core as mx
    import qwen4_kernels as K
    done = K.patch(model, **STAGES)
    K.set_profile(profile)
    if wired:  # as mlx_lm.stream_generate and mlx_lm.server set it; without it prefill is slower
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    return done


def load(model=DEFAULT_MODEL, profile="fast", wired=True):
    """(model, tokenizer) with the kernels applied. tokenizer: qwen4_tok.Tok (encode, decode, eos_ids)."""
    import qwen4_tok
    m, tok = qwen4_tok.load(resolve(model))
    if profile != "stock":
        patch(m, profile, wired)
    return m, tok
