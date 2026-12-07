"""Qwen4 tokenizer without the checkpoint's remote code: the same tiktoken Encoding that tokenization_qwen4.py builds
(pattern and special-token layout copied from it, 2026-12-04), from the repo's tiktoken.model data file.

load(model_dir) -> (model, Tok); Tok has encode(text) -> list[int], decode(ids) -> str, eos_ids.
"""
import json, pathlib

import tiktoken
from tiktoken.load import load_tiktoken_bpe

PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
       r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
       r"|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+"
       r"|\s+(?!\S)"
       r"|\s+")
N_RESERVED = 276


class Tok:
    def __init__(self, model_dir):
        d = pathlib.Path(model_dir)
        cfg = json.loads((d / "tokenizer_config.json").read_text())
        known = {int(i): t["content"] for i, t in cfg.get("added_tokens_decoder", {}).items()}
        ranks = load_tiktoken_bpe(str(d / "tiktoken.model"))
        first = len(ranks)
        self.special = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + N_RESERVED)}
        self.enc = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=self.special)
        self.eos_ids = {self.special[t] for t in ("<|im_end|>", "<|endoftext|>") if t in self.special}

    def encode(self, text, allow_special=False):
        return self.enc.encode(text, allowed_special="all" if allow_special else set(), disallowed_special=())

    def decode(self, ids):
        return self.enc.decode(list(ids))


def load(model_dir):
    from mlx_lm.utils import load_model
    model, _ = load_model(pathlib.Path(model_dir))
    tok_dir = pathlib.Path(model_dir)
    if not (tok_dir / "tiktoken.model").exists():  # e.g. mlx-community 4bit-text ships tokenizer.json only: same vocab
        from huggingface_hub import hf_hub_download  # the two small tokenizer files of the oQ4e checkpoint only
        repo = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
        tok_dir = pathlib.Path(hf_hub_download(repo, "tiktoken.model")).parent
        hf_hub_download(repo, "tokenizer_config.json")
    return model, Tok(tok_dir)
