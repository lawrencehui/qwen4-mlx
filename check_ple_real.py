"""Stage P on the real weights: the fused n-gram lookup vs mlx's own ops, on Qwen4-35B-A3B's PLE layer.

python check_ple_real.py MODEL_DIR

1. Embedding: stock NGramEmbedding vs the two kernels on random token histories (EOS tokens mixed in, so the
   "tokens before an EOS read as EOS" rule runs), S = 1, 3, 16. Must be bitwise equal.
2. Whole PLE layer: stock one-token calls vs the stage P call over S tokens (verify mode): output, the conv
   state and the token state after every token. S = 1 must be bitwise equal. S > 1 is reported, not gated:
   measured 2026-12-04, S = 2 is bitwise and S = 3, 8 differ by single bf16 steps in about 0.5% of elements
   (which op causes it was not isolated). kl_check_mtp.py covers the effect on the output.
3. Time of one PLE call, stock vs stage P, S = 1, and of S = 2, 3 (stock: one call per token).
Writes results/check_ple_real.json.
"""
import json, pathlib, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_tok  # noqa: E402


def med(fn, n=40, warm=10):
    ts = []
    for i in range(n + warm):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts[warm:]) * 1e3


def f32(a):
    return a.astype(mx.float32)


def main():
    model, tok = qwen4_tok.load(sys.argv[1])
    layer = next(l for l in model.model.layers if l.ple is not None)
    li = model.model.layers.index(layer)
    ple, emb = layer.ple, layer.ple.ple_embedding
    n, eos, vocab = emb.ngram_size, emb.eos_token_id, model.args.text.vocab_size
    assert K._ple_embed_ok(emb)
    print(f"PLE on layer {li}; heads {len(emb.ngram_embedding)}; eos {eos}; vocab {vocab}", flush=True)
    mx.random.seed(7)
    out = {}

    def history(S):
        h = mx.random.randint(0, vocab, (1, n - 1 + S))
        return mx.where(mx.random.uniform(shape=h.shape) < 0.15, eos, h)

    def fresh(hist_prev, state=None):
        c = model.make_cache()[li]
        c[3] = hist_prev ^ eos
        c[2] = state
        return c

    # ---- 1. embedding
    bad, total = 0, 0
    for S in (1, 3, 16):
        for trial in range(100):
            h = history(S)
            ref = emb(h[:, n - 1:], fresh(h[:, : n - 1]))
            got = K._ple_embed(emb, h.astype(mx.int32), S)
            assert ref.shape == got.shape and ref.dtype == got.dtype, (ref.shape, got.shape, ref.dtype, got.dtype)
            bad += int((f32(ref) != f32(got)).sum().item())
            total += ref.size
    out["embedding_elements"] = total
    out["embedding_differ"] = bad
    print(f"1. embedding: {bad} of {total} elements differ", flush=True)

    # ---- 2. whole layer, with rollback states
    hc_dim = ple.d * ple.hc
    nst = ple.short_conv_state_len
    worst, by_s = 0, {}
    for S in (1, 2, 3, 8):
        for trial in range(10):
            h = history(S)
            hidden = mx.random.normal((1, S, hc_dim)).astype(mx.bfloat16)
            state = mx.random.normal((1, nst, hc_dim)).astype(mx.bfloat16)
            K.FLAGS["P"], K.FLAGS["V"] = False, False
            c = fresh(h[:, : n - 1], state)
            outs, recs = [], []
            for t in range(S):
                outs.append(K._orig_ple_call(ple, hidden[:, t:t + 1], h[:, n - 1 + t: n + t], c))
                recs.append((c[2], c[3]))
            ref = mx.concatenate(outs, axis=1)
            K.FLAGS["P"], K.FLAGS["V"] = True, True
            c2 = fresh(h[:, : n - 1], state)
            got = K._ple_call(ple, hidden, h[:, n - 1:], c2)
            d = int((f32(ref) != f32(got)).sum().item())
            for (a, b), (a2, b2) in zip(recs, c2._v_ple):
                d += int((f32(a) != f32(a2)).sum().item()) + int((b != b2).sum().item())
            d += int((f32(recs[-1][0]) != f32(c2[2])).sum().item()) + int((recs[-1][1] != c2[3]).sum().item())
            rel = float((mx.abs(f32(ref) - f32(got)).max() / mx.abs(f32(ref)).max()).item())
            prev = by_s.get(S, (0, 0.0, 0))
            by_s[S] = (max(prev[0], d), max(prev[1], rel), ref.size)
            if S == 1:
                worst = max(worst, d)
    out["layer"] = {str(k): {"differ_max": v[0], "max_rel_diff": v[1], "output_elements": v[2]} for k, v in by_s.items()}
    for k, v in by_s.items():
        print(f"2. PLE layer + per-token states, S={k}: at most {v[0]} elements differ "
              f"(output has {v[2]}); largest |diff| / max|out| {v[1]:.2e}", flush=True)
    print(f"   kinds: key_proj {type(ple.key_proj).__name__}, value_proj {type(ple.value_proj).__name__}", flush=True)

    # ---- 3. time
    for S in (1, 2, 3):
        h = history(S)
        hidden = mx.random.normal((1, S, hc_dim)).astype(mx.bfloat16)
        state = mx.random.normal((1, nst, hc_dim)).astype(mx.bfloat16)
        mx.eval(h, hidden, state)

        def stock():
            K.FLAGS["P"], K.FLAGS["V"] = False, False
            c = fresh(h[:, : n - 1], state)
            o = [K._orig_ple_call(ple, hidden[:, t:t + 1], h[:, n - 1 + t: n + t], c) for t in range(S)]
            mx.eval(o, c[2], c[3])

        def fused():
            K.FLAGS["P"], K.FLAGS["V"] = True, S > 1
            c = fresh(h[:, : n - 1], state)
            o = K._ple_call(ple, hidden, h[:, n - 1:], c)
            mx.eval(o, c[2], c[3])

        a, b = med(stock), med(fused)
        out[f"ms_S{S}"] = {"stock": a, "stage_P": b}
        print(f"3. S={S}: stock {a:.2f} ms, stage P {b:.2f} ms", flush=True)
    (HERE / "results" / "check_ple_real.json").write_text(json.dumps(out, indent=2))
    ok = bad == 0 and worst == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
