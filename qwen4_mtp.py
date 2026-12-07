"""Qwen4's native MTP head as a speculative drafter, on mlx_lm's qwen4_exp with the qwen4_kernels port.

The loop (greedy only) follows mlx-vlm 0.8.3's `_mtp_rounds` + `AutoregressiveMTPDraftModel`:
  round: the head drafts block-1 tokens; the target runs [last token, drafts] in ONE forward (verify) and its
  own argmax at every position says how many drafts stand; the target caches roll back to the last kept token.
What differs from mlx-vlm:
  - the verify forward uses the port's kernels at S > 1 (qwen4_kernels FLAGS["V"]): Gated DeltaNet and the PLE run
    one kernel call per token, so the state after every token is already there and rollback is a pick, not a re-run;
  - the target's argmax for all block positions is one lm_head matmul, evaluated together with the drafts, so a
    round has one GPU sync;
  - optional draft vocabulary (the CUDA fork's 40.5K idea): the head's lm_head reads only the rows of a token subset.

load_drafter(model_dir, model) -> Drafter        generate(model, drafter, prompt_ids, max_tokens, block) -> tokens
"""
import dataclasses, glob, json, pathlib

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp import checkpoint as CK
from mlx_lm.models.qwen4_exp import layers as L

import qwen4_kernels as K

# ------------------------------------------------------------------------------------------------ target


def target_hyper(model, ids, cache):
    """Qwen4ExpModel.__call__ without its final mixer: the hyper-connection state [B, S, hc * d]."""
    m = model.model
    h = m.embed_tokens(ids)
    attn_cache = cache[m.first_attention]
    mask = create_attention_mask(h, cache=attn_cache[0] if attn_cache is not None else None)
    conv_mask = create_ssm_mask(h, cache=cache[m.first_linear])
    h = mx.tile(h, (1, 1, m.hc))
    for layer, c in zip(m.layers, cache, strict=True):
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
    return h


def target_argmax(model, hyper):
    return mx.argmax(model.lm_head(model.model.hyper_connection_mixer(hyper)), axis=-1)


def commit(model, cache, keep, S):
    """After a verify forward of S tokens, keep the first `keep`: pick the recorded recurrent states, trim the KV."""
    for layer, c in zip(model.layers, cache, strict=True):
        if isinstance(c, ArraysCache):
            rec = c.__dict__.pop("_v_gdn")
            assert len(rec) == S, (len(rec), S)
            c[0], c[1] = rec[keep - 1]
            if layer.ple is not None:
                rec = c.__dict__.pop("_v_ple")
                assert len(rec) == S
                c[2], c[3] = rec[keep - 1]
        elif S > keep:
            c.trim(S - keep)


def commit_stock(model, cache, keep, S):
    """commit() for an unpatched target: no per-token states exist, so a partly rejected block restores the
    snapshot taken before the verify and re-runs the kept tokens (what a port without the kernels would pay)."""
    snap = SNAP.pop("s")
    if S == keep:
        return
    ids = SNAP.pop("ids")
    for c, s in zip(cache, snap, strict=True):
        if s is None:
            c.trim(S)
        else:
            c.cache = list(s)
    mx.eval(target_hyper(model, ids[:, :keep], cache))


SNAP = {}


def snapshot_caches(cache):
    """Handles to a cache list's state, so a graph built on top of it can be thrown away. The KV buffers are
    updated in place (the Python array is re-pointed), so each gets a second handle to its current value."""
    snap = []
    for c in cache:
        if isinstance(c, ArraysCache):
            snap.append((list(c.cache), c.__dict__.get("_v_gdn"), c.__dict__.get("_v_ple")))
        else:
            snap.append([(mx.array(k.keys) if k.keys is not None else None,
                          mx.array(k.values) if k.values is not None else None, k.offset) for k in c.caches])
    return snap


def restore_caches(cache, snap):
    for c, s in zip(cache, snap, strict=True):
        if isinstance(c, ArraysCache):
            c.cache = list(s[0])
            for name, rec in (("_v_gdn", s[1]), ("_v_ple", s[2])):
                if rec is None:
                    c.__dict__.pop(name, None)
                else:
                    c.__dict__[name] = rec
        else:
            for k, (keys, values, offset) in zip(c.caches, s, strict=True):
                k.keys, k.values, k.offset = keys, values, offset


def cache_arrays(cache):
    out = []
    for c in cache:
        for cc in (c.caches if isinstance(c, CacheList) else [c]):
            if isinstance(cc, ArraysCache):
                out += [a for a in cc.cache if a is not None]
            elif cc.keys is not None:
                out += [cc.keys, cc.values]
    return out


# ------------------------------------------------------------------------------------------------ drafter


class Drafter(nn.Module):
    """Qwen4's MTP head: fuse (token embedding, target hyper state) -> one QSA decoder layer -> mixer."""

    def __init__(self, targs):
        super().__init__()
        d, hc = targs.hidden_size, targs.hc_count
        self.d, self.hc = d, hc
        largs = dataclasses.replace(targs, num_hidden_layers=1, layer_types=["full_attention"], ple_layer_ids=[])
        self.pre_fc_norm_embedding = L.RMSNorm(d, eps=targs.rms_norm_eps)
        # One RMS over all hc streams together, then each stream is projected.
        self.pre_fc_norm_hidden = L.RMSNorm(hc * d, eps=targs.rms_norm_eps)
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        self.layers = [L.DecoderLayer(largs, layer_idx=0)]
        self.hyper_connection_mixer = L.GatedResidual(largs, use_combine=False)

    def bind(self, model, vocab_ids=None):
        self._embed = model.model.embed_tokens
        self._head = model.lm_head
        self._sub = None
        if vocab_ids is not None:
            h = model.lm_head
            ids = mx.array(sorted(set(int(i) for i in vocab_ids)), dtype=mx.uint32)
            w, s = h.weight[ids], h.scales[ids]
            b = h.biases[ids] if h.get("biases") is not None else None
            mx.eval(ids, w, s, *([b] if b is not None else []))
            self._sub = {"ids": ids, "w": w, "s": s, "b": b, "gs": h.group_size, "bits": h.bits, "mode": h.mode}
        self.reset()
        return self

    def reset(self):
        self.cache = [CacheList(KVCache(), KVCache())]
        self.seed = None  # (token [1, 1], drafter hyper state [1, 1, hc * d]) for the next draft
        self.appended = 0

    def argmax(self, mixed):
        if self._sub is None:
            return mx.argmax(self._head(mixed), axis=-1)
        f = self._sub
        logits = mx.quantized_matmul(mixed, f["w"], f["s"], f["b"], transpose=True, group_size=f["gs"],
                                     bits=f["bits"], mode=f["mode"])
        return f["ids"][mx.argmax(logits, axis=-1)].astype(mx.int32)

    def forward(self, tokens, hyper):
        """tokens [1, S] with the target (or own) hyper state at the position before each -> (mixed, hyper)."""
        emb = self._embed(tokens)
        pe = self.fc_embedding(self.pre_fc_norm_embedding(emb))
        hs = self.pre_fc_norm_hidden(hyper).reshape(*hyper.shape[:-1], self.hc, self.d)
        h = (pe[..., None, :] + self.fc_hidden(hs)).reshape(hyper.shape)
        c = self.cache[0]
        mask = create_attention_mask(h, cache=c[0])
        h = self.layers[0](h, mask=mask, conv_mask=None, cache=c, ids=tokens)
        return self.hyper_connection_mixer(h), h

    def _set_seed(self, mixed, h):
        self.seed = (self.argmax(mixed[:, -1:]), h[:, -1:])

    def prefill(self, prompt, hyper, first):
        """prompt [1, n] and the target hyper state at every prompt position; `first` [1, 1] is the target's
        first new token. Entry i pairs token i+1 with the state at i."""
        shifted = mx.concatenate([prompt[:, 1:], first], axis=1)
        self._set_seed(*self.forward(shifted, hyper))
        self.appended = 0

    def draft(self, n):
        """n draft tokens, each [1, 1] (lazy). The first is the seed left by prefill / accept."""
        tok, h = self.seed
        self.seed = None
        toks = [tok]
        self.appended = 0
        while len(toks) < n:
            mixed, h = self.forward(tok, h)
            self.appended += 1
            tok = self.argmax(mixed)
            toks.append(tok)
        return toks

    def accept(self, verify_hyper, drafts, accepted, bonus):
        """Roll the head's cache back to the accepted drafts, then add the entries the verify made exact.
        drafts [1, n] and bonus [1, 1] are arrays (lazy is fine); accepted is an int."""
        keep = min(accepted, self.appended)
        if self.appended > keep:
            self.cache[0].trim(self.appended - keep)
        toks = bonus if keep == accepted else mx.concatenate([drafts[:, keep:accepted], bonus], axis=1)
        self._set_seed(*self.forward(toks.astype(mx.int32), verify_hyper[:, keep:accepted + 1]))
        self.appended = 0

    def snapshot(self):
        return (snapshot_caches(self.cache), self.seed, self.appended)

    def restore(self, snap):
        restore_caches(self.cache, snap[0])
        self.seed, self.appended = snap[1], snap[2]

    def state(self):
        return [a for a in cache_arrays(self.cache)] + (list(self.seed) if self.seed else [])


def load_drafter(model_dir, model, fuse=True):
    d = pathlib.Path(model_dir)
    cfg = json.loads((d / "config.json").read_text())
    qcfg = cfg.get("quantization") or {}
    w, fold = {}, False
    for f in sorted(glob.glob(str(d / "*.safetensors"))):
        for k, v in mx.load(f).items():
            # The rule of mlx_lm's sanitize: this layout stores the norms as `w` for a `1 + w` scale.
            fold = fold or k.startswith("model.language_model.") or (
                k.startswith("language_model.") and ".ngram_embedding.shards." in k)
            for p in ("language_model.mtp.", "model.mtp.", "mtp."):
                if k.startswith(p):
                    w[k[len(p):]] = v
                    break
    assert w, "no mtp.* tensors in the checkpoint"
    fold_suffixes = CK._FOLD_ONE + ("pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")
    for k in list(w):
        if fold and k.endswith(fold_suffixes):
            w[k] = 1.0 + w[k]
    for k in [k for k in w if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        CK._merge_linears(w, [p + "input_mix_weight_down", p + "block_inject_weight"],
                          target=p + "input_mix_weight_down")

    dr = Drafter(model.args.text)

    def pred(path, m):
        if not hasattr(m, "to_quantized") or f"{path}.scales" not in w:
            return False
        q = qcfg.get("mtp." + path)
        return {k: q[k] for k in ("group_size", "bits", "mode") if k in q} if isinstance(q, dict) else True

    nn.quantize(dr, group_size=qcfg.get("group_size", 64), bits=qcfg.get("bits", 4),
                mode=qcfg.get("mode", "affine"), class_predicate=pred)
    dr.load_weights(list(w.items()), strict=True)
    dr.eval()
    mx.eval(dr.parameters())
    if fuse:
        K.fuse_layer(dr.layers[0])
    return dr


# ------------------------------------------------------------------------------------------------ loop


CHUNK, CHUNK_OVER = 2048, 8192


def start(model, drafter, prompt_ids, cache):
    """Prefill target and drafter on the prompt; returns the target's first new token [1, 1], evaluated.
    Prompts over CHUNK_OVER tokens go through in CHUNK-token pieces (as mlx_lm's generate_step prefills), so
    attention never holds an n x n score matrix; shorter prompts take the one-shot path the 512/4096 results used."""
    n = len(prompt_ids)
    prompt = mx.array([prompt_ids])
    if n <= CHUNK_OVER:
        hyper = target_hyper(model, prompt, cache)
        first = target_argmax(model, hyper[:, -1:])
        drafter.reset()
        drafter.prefill(prompt, hyper, first)
        mx.eval(first, cache_arrays(cache), drafter.state())
        return first
    hypers = []
    for a in range(0, n, CHUNK):
        h = target_hyper(model, prompt[:, a:a + CHUNK], cache)
        mx.eval(h, cache_arrays(cache))
        hypers.append(h)
        mx.clear_cache()
    first = target_argmax(model, hypers[-1][:, -1:])
    shifted = mx.concatenate([prompt[:, 1:], first], axis=1)
    drafter.reset()
    for k, a in enumerate(range(0, n, CHUNK)):
        out = drafter.forward(shifted[:, a:a + CHUNK], hypers[k])
        mx.eval(out, drafter.state())
    drafter._set_seed(*out)
    drafter.appended = 0
    mx.eval(first, drafter.state())
    return first



def generate(model, drafter, prompt_ids, max_tokens, block=3, stats=None):
    """Greedy tokens. block = verify width (1 kept token + block-1 drafts). Sets FLAGS["V"]."""
    K.FLAGS["V"] = True
    cache = model.make_cache()
    first = start(model, drafter, prompt_ids, cache)
    b = int(first.item())
    out = [b]
    yield b
    while len(out) < max_tokens:
        bs = min(block, max_tokens - len(out) + 1)
        if bs <= 1:
            break
        drafts = drafter.draft(bs - 1)
        ids = mx.concatenate([mx.array([[b]])] + [t.astype(mx.int32) for t in drafts], axis=1)
        if commit is commit_stock:
            SNAP["s"] = [list(c.cache) if isinstance(c, ArraysCache) else None for c in cache]
            SNAP["ids"] = ids
        vh = target_hyper(model, ids, cache)
        tt = target_argmax(model, vh)
        mx.eval(ids, tt)
        ids_l, tt_l = ids[0].tolist(), tt[0].tolist()
        a = 0
        while a < bs - 1 and ids_l[a + 1] == tt_l[a]:
            a += 1
        new = tt_l[: a + 1]
        commit(model, cache, a + 1, bs)
        drafter.accept(vh, ids[:, 1:], a, mx.array([[new[-1]]]))
        if stats is not None:
            stats.append((bs - 1, a))
        b = new[-1]
        for t in new:
            out.append(t)
            yield t
            if len(out) >= max_tokens:
                return
        if len(out) % 256 == 0:
            mx.clear_cache()


def generate_pipelined(model, drafter, prompt_ids, max_tokens, block=3, stats=None):
    """generate(), with the next round's graph built while the GPU runs the current round.

    A round's result (how many drafts stood) is only known after its eval, and generate() builds the next
    round after that, with the GPU idle. Here the next round is built before the result is read, on the guess
    that every draft stood (true for most rounds). If the guess holds, the graph is launched at once. If not,
    the caches go back to a snapshot taken before the guess, the round is committed as it really went, and the
    next round is built again: the cost of a wrong guess is Python time only, nothing wrong is evaluated.
    `block` is an int, or a callable(stats) -> int to pick the block per round.
    """
    K.FLAGS["V"] = True
    pick = block if callable(block) else (lambda _stats: block)
    hist = stats if stats is not None else []
    cache = model.make_cache()
    first = start(model, drafter, prompt_ids, cache)
    out = [int(first.item())]
    yield out[0]

    def build(b, n_out):
        """One round after `n_out` emitted tokens: drafts + verify, as a lazy graph."""
        bs = min(pick(hist), max_tokens - n_out + 1)
        if bs <= 1:
            return None
        drafts = drafter.draft(bs - 1)
        ids = mx.concatenate([b.astype(mx.int32)] + [t.astype(mx.int32) for t in drafts], axis=1)
        vh = target_hyper(model, ids, cache)
        return ids, target_argmax(model, vh), vh, bs

    rnd = build(first.reshape(1, 1), len(out))
    if rnd is not None:
        mx.async_eval(rnd[0], rnd[1])
    while rnd is not None:
        ids, tt, vh, bs = rnd
        # Guess: every draft of this round stands.
        snap = (snapshot_caches(cache), drafter.snapshot())
        commit(model, cache, bs, bs)
        drafter.accept(vh, ids[:, 1:], bs - 1, tt[:, bs - 1:bs])
        nxt = build(tt[:, bs - 1:bs], len(out) + bs)
        ids_l, tt_l = ids[0].tolist(), tt[0].tolist()  # waits for this round
        a = 0
        while a < bs - 1 and ids_l[a + 1] == tt_l[a]:
            a += 1
        if a < bs - 1:
            nxt = None
            restore_caches(cache, snap[0])
            drafter.restore(snap[1])
            commit(model, cache, a + 1, bs)
            drafter.accept(vh, ids[:, 1:], a, mx.array([[tt_l[a]]]))
            nxt = build(mx.array([[tt_l[a]]]), len(out) + a + 1)
        del snap  # the KV buffers must have one owner again before the next eval, or their update copies them
        if nxt is not None:
            mx.async_eval(nxt[0], nxt[1])
        hist.append((bs - 1, a))
        for t in tt_l[: a + 1]:
            out.append(t)
            yield t
            if len(out) >= max_tokens:
                return
        rnd = nxt
        if len(out) % 256 == 0:
            mx.clear_cache()


# A round with 2 drafts costs this many times a round with 1 (verify of 3 tokens + 2 head steps over verify of 2
# + 1 head step; measured 1.35 at a 512-token context and 1.30 at 4096 on an M1 Max).
COST_3_OVER_2 = 1.33


def adaptive_block(hist, probe_every=8, window=48):
    """Block for the next round: 3 (two drafts) when the second draft stands often enough to pay for the longer
    verify, else 2. hist is the (drafted, accepted) list of the rounds so far. The share of second drafts that
    stand is only seen in rounds with two drafts, so the first rounds and every `probe_every`-th round use 3."""
    n = len(hist)
    if n < 8 or n % probe_every == 0:
        return 3
    recent = hist[-window:]
    p1 = sum(a >= 1 for _, a in recent) / len(recent)
    two = [a for d, a in recent if d >= 2 and a >= 1]
    if len(two) < 4 or p1 == 0:
        return 3
    p2 = sum(a >= 2 for a in two) / len(two)
    # tokens per unit cost: (1 + p1 + p1 p2) / COST vs (1 + p1)
    return 3 if 1 + p1 + p1 * p2 > COST_3_OVER_2 * (1 + p1) else 2
