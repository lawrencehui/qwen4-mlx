"""Stage E (router logits from one wide kernel) on a tiny random Qwen4 (test_mixer_tiny's, with hidden size 128
so the kernel's 32 lanes each get a 4-input slice, the loop shape the real model uses with 64).

All stages are patched once; E is then switched with qwen4_kernels.FLAGS, so it is compared against the same
patched model without it. Stage E is not bitwise: its float32 sum runs in another order than mlx's matmul.

1. Unit: every MoE block, random x, S = 1 and 3 (verify mode): stock router ops vs the kernel + route kernel.
   The picked expert sets must be equal and the routing weights within 1e-4.
2. Mutations of the kernel (a partial sum dropped; the weight row of the next expert) must fail check 1.
3. End to end, teacher-forced, E on vs off: every logit within 5% of the logit scale.
"""
import pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_port_tiny import run  # noqa: E402
from test_mixer_tiny import make, forced  # noqa: E402


def stock_route(mlp, x):
    logits = mlp.gate(x.astype(mx.float32))
    idx = mx.argpartition(-logits, mlp.top_k - 1, axis=-1)[..., : mlp.top_k]
    return idx, mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)


def by_expert(idx, w, E):
    """Weights scattered to a dense [.., E] row, so two orders of the same picks compare equal."""
    dense = mx.zeros((*idx.shape[:-1], E))
    return mx.put_along_axis(dense, idx.astype(mx.int32), w, axis=-1)


def route_unit(mlps, K, inputs):
    """inputs(i, mlp) -> list of x. Returns (routings, routings whose expert set differs, max |weight diff|)."""
    n, bad, wd = 0, 0, 0.0
    was = K.FLAGS.get("E"), K.FLAGS.get("V")
    K.FLAGS["E"] = True
    for i, mlp in enumerate(mlps):
        E = mlp.gate.weight.shape[0]
        for x in inputs(i, mlp):
            K.FLAGS["V"] = x.shape[1] > 1
            assert K._logits_ok(mlp, x), f"MoE block {i} not eligible for stage E"
            i0, w0 = stock_route(mlp, x)
            i1, w1 = K._route(mlp, x)
            a, b = by_expert(i0, w0, E), by_expert(i1, w1, E)
            bad += int(((a > 0) != (b > 0)).any(axis=-1).sum().item())
            n += x.shape[1]
            wd = max(wd, float(mx.abs(a - b).max().item()))
    K.FLAGS["E"], K.FLAGS["V"] = was
    return n, bad, wd


def main():
    model = make(hidden=128)
    mx.random.seed(1)
    ids = [int(x) for x in mx.random.randint(2, 10_000, (40,)).tolist()]
    _, _, bt = run(model, ids)
    import qwen4_kernels as K
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True))
    mlps = [l.mlp for l in model.model.layers]
    ok = True

    def rnd(i, mlp):
        out = []
        for S in (1, 3):
            mx.random.seed(500 + 11 * i + S)
            out.append((mx.random.normal((1, S, mlp.gate.weight.shape[1])) * 2).astype(mx.bfloat16))
        return out

    n, bad, wd = route_unit(mlps, K, rnd)
    print(f"1. router kernel vs stock: {bad} of {n} routings pick a different expert set; max|weight diff| {wd:.2g}")
    ok &= bad == 0 and wd < 1e-4

    src = K._LOGITS_SRC
    muts = {"a partial sum dropped": ("(a0 + a1) + (a2 + a3)", "(a0 + a1) + a2"),
            "weight row of the next expert": ("const uint wo = e * D + lane * LW;",
                                              "const uint wo = ((e + 1) % E) * D + lane * LW;")}
    for name, (old, new) in muts.items():
        assert old in src, name
        K._LOGITS_SRC = src.replace(old, new)
        K._logits_kernels.clear()
        n, bad2, wd2 = route_unit(mlps, K, rnd)
        seen = bad2 > 0 or wd2 > 1e-2
        print(f"2. mutation '{name}': {bad2} of {n} sets differ, weight diff {wd2:.2g} -> {'seen' if seen else 'MISSED'}")
        ok &= seen
    K._LOGITS_SRC = src
    K._logits_kernels.clear()

    K.FLAGS["E"] = False
    base = forced(model, ids, bt)
    K.FLAGS["E"] = True
    got = forced(model, ids, bt)
    scale = float(mx.abs(base[0]).max().item())
    dd = [float(mx.abs(x - y).max().item()) for x, y in zip(base, got)]
    print(f"3. stage E on vs off, teacher-forced: max|logit diff| {max(dd):.3g} (logit scale {scale:.3g}); "
          f"{sum(x == 0 for x in dd)}/{len(dd)} steps bitwise equal")
    ok &= max(dd) <= 5e-2 * scale
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
