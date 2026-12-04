"""qwen4_mtp on the tiny random Qwen4 of test_port_tiny: is speculative decode with rollback the same as plain
greedy decode?

1. Verify forward: stock model, S-token forward after a 40-token prefill, vs the patched model in verify mode
   (FLAGS["V"], kernels at S > 1): logits compared bitwise for S = 2, 3, 4.
2. Rollback: stock cache after prefill + the first `keep` tokens, vs patched cache after prefill + verify of S
   tokens + commit(keep): every recurrent state and the valid KV rows, for every (S, keep).
3. Loop: generate() with a drafter whose drafts are the true next tokens with errors injected by pattern
   (never, always, alternate, pseudo-random), blocks 2, 3, 4: tokens must equal stock greedy decode.
   The drafter is the real Drafter class (random weights) with its argmax replaced, so its cache trimming runs;
   its cache length must end at prompt + accepted + bonus entries.
4. The same for generate_pipelined (next round built on the guess that every draft stands, undone if not).
Mutation checks (commit keeps the wrong state; a wrong guess is not undone) must FAIL, so a pass means the
rollback paths are exercised.
"""
import pathlib, sys

import mlx.core as mx
import mlx.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_port_tiny import make  # noqa: E402

N_PROMPT, N_GEN = 40, 48


def states(model, cache):
    out = []
    for layer, c in zip(model.layers, cache):
        if hasattr(c, "caches"):
            for cc in c.caches:
                out += [cc.keys[..., : cc.offset, :], cc.values[..., : cc.offset, :]]
        else:
            out += [a for a in c.cache if a is not None]
    return [a.astype(mx.float32) if a.dtype in (mx.bfloat16, mx.float16) else a for a in out]


def maxdiff(xs, ys):
    assert len(xs) == len(ys), (len(xs), len(ys))
    worst = 0.0
    for x, y in zip(xs, ys):
        assert x.shape == y.shape, (x.shape, y.shape)
        worst = max(worst, float(mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max().item()))
    return worst


def main():
    model = make()
    mx.random.seed(1)
    ids = [int(x) for x in mx.random.randint(2, 10_000, (N_PROMPT,)).tolist()]

    # ---- stock references
    cache = model.make_cache()
    logits = model(mx.array([ids]), cache=cache)
    ref = [int(mx.argmax(logits[:, -1], axis=-1).item())]
    for _ in range(N_GEN - 1):
        ref.append(int(mx.argmax(model(mx.array([[ref[-1]]]), cache=cache)[:, -1], axis=-1).item()))
    blk_logits, keep_states = {}, {}
    for S in (2, 3, 4):
        c = model.make_cache()
        mx.eval(model(mx.array([ids]), cache=c))
        blk_logits[S] = model(mx.array([ref[:S]]), cache=c).astype(mx.float32)
        mx.eval(blk_logits[S])
    for keep in (1, 2, 3, 4):
        c = model.make_cache()
        mx.eval(model(mx.array([ids]), cache=c))
        mx.eval(model(mx.array([ref[:keep]]), cache=c))
        keep_states[keep] = states(model, c)
        mx.eval(keep_states[keep])

    # ---- patched
    import qwen4_kernels as K
    import qwen4_mtp as M
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, P=True, E=True))
    K.FLAGS["V"] = True
    ok = True

    calls = {"n": 0}
    orig = K._gdn_kernel

    def counted(*a, **k):
        calls["n"] += 1
        return orig(*a, **k)

    K._gdn_kernel = counted
    for S in (2, 3, 4):
        c = model.make_cache()
        mx.eval(M.target_hyper(model, mx.array([ids]), c))
        calls["n"] = 0
        h = M.target_hyper(model, mx.array([ref[:S]]), c)
        lg = model.lm_head(model.model.hyper_connection_mixer(h)).astype(mx.float32)
        d = float(mx.abs(lg - blk_logits[S]).max().item())
        print(f"1. verify S={S}: max|logit diff| vs stock {d:.3g}; kernel A lookups {calls['n']}")
        ok &= d == 0.0 and calls["n"] == 6
        for keep in range(1, S + 1):
            c2 = model.make_cache()
            mx.eval(M.target_hyper(model, mx.array([ids]), c2))
            mx.eval(M.target_hyper(model, mx.array([ref[:S]]), c2))
            M.commit(model, c2, keep, S)
            d = maxdiff(states(model, c2), keep_states[keep])
            print(f"2. rollback S={S} keep={keep}: max|state diff| vs stock {d:.3g}")
            ok &= d == 0.0

    class OracleHead(M.Drafter):
        """The real head's forward and cache handling; the drafted token is the true one, or a wrong one."""

        def argmax(self, mixed):
            i = self.pos + self._k
            self._k += 1
            t = ref[i] if i < len(ref) else 0
            if self.wrong(i):
                t = (t + 1) % 10_000
            return mx.array([[t]])

        def prefill(self, prompt, hyper, first):
            self.pos, self._k = 1, 0
            super().prefill(prompt, hyper, first)

        def accept(self, vh, drafts, a, bonus):
            self.pos += a + 1
            self._k = 0
            super().accept(vh, drafts, a, bonus)

        def snapshot(self):
            return (super().snapshot(), self.pos, self._k)

        def restore(self, snap):
            super().restore(snap[0])
            self.pos, self._k = snap[1], snap[2]

    head = OracleHead(model.args.text)
    nn.quantize(head, 32, 4, class_predicate=lambda path, m: hasattr(m, "to_quantized")
                and not path.endswith("mlp.gate") and m.weight.shape[-1] % 32 == 0)
    head.set_dtype(mx.bfloat16)
    head.eval()
    mx.eval(head.parameters())
    K.fuse_layer(head.layers[0])
    head.bind(model)
    patterns = {"never wrong": lambda i: False, "always wrong": lambda i: True, "alternate": lambda i: i % 2 == 0,
                "pseudo-random": lambda i: (i * 2654435761) % 7 < 3}

    def loop_ok(label, gen=None):
        good = True
        gen = gen or M.generate
        for block in (2, 3, 4):
            for name, fn in patterns.items():
                head.wrong = fn
                stats = []
                toks = list(gen(model, head, ids, N_GEN, block=block, stats=stats))
                mx.eval(head.state())
                same = toks == ref
                acc = sum(a for _, a in stats)
                want = N_PROMPT + sum(a + 1 for _, a in stats)
                off = head.cache[0][0].offset
                print(f"{label} block {block}, {name}: tokens same {same}; accepted {acc}/{sum(n for n, _ in stats)}"
                      f"; head cache {off} (want {want})")
                good &= same and off == want
        return good

    ok &= loop_ok("3.")
    ok &= loop_ok("4. pipelined", M.generate_pipelined)

    # ---- mutation: commit keeps the state one token late
    real_commit = M.commit
    M.commit = lambda model, cache, keep, S: real_commit(model, cache, min(keep + 1, S), S)
    mutated = loop_ok("   mutation")
    M.commit = real_commit
    print("mutation detected:", not mutated)
    ok &= not mutated
    # ---- mutation of the pipelined loop: a wrong guess is not rolled back
    real_restore = M.restore_caches
    def kv_only(cache, snap):  # undo the KV buffers but leave the recurrent states of the wrong guess
        for c, s_ in zip(cache, snap):
            if hasattr(c, "caches"):
                for k, (keys, values, offset) in zip(c.caches, s_):
                    k.keys, k.values, k.offset = keys, values, offset
            else:
                for name, rec in (("_v_gdn", s_[1]), ("_v_ple", s_[2])):
                    c.__dict__[name] = rec

    real_commit2 = M.commit
    M.restore_caches = kv_only
    M.commit = lambda model, cache, keep, S: real_commit2(model, cache, S, S) if keep < S else real_commit2(model, cache, keep, S)
    mutated = loop_ok("   mutation (states not undone)", M.generate_pipelined)
    M.restore_caches, M.commit = real_restore, real_commit2
    print("pipelined mutation detected:", not mutated)
    ok &= not mutated
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
