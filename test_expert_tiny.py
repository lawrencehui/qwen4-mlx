"""Stage X (the experts' gate|up + SwiGLU and down projections as direct kernels) on a tiny random Qwen4:
test_mixer_tiny's model with hidden size 1024 and expert hidden size 512, so the kernels' 512-value blocks run
with two blocks on the way in and one on the way down (4 and 1 in the real model). Run for expert quantization
groups of 64 (the real model's) and 32.

Stage X is bitwise: it does mlx's qmv sums in mlx's order. All stages are patched once; X is then switched with
qwen4_kernels.FLAGS, so it is compared against the same patched model without it.

1. Unit: every MoE block's SwitchGLU on random x and random expert picks, S = 1 and 3 (verify mode): the kernels
   vs the port's gather_qmm path (itself bitwise stock, test_port_tiny). No element may differ.
2. Mutations of the kernels must each change the output of check 1.
3. End to end, teacher-forced, X on vs off: every step's logits bitwise equal.
"""
import pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_port_tiny import run  # noqa: E402
from test_mixer_tiny import make, forced  # noqa: E402


def switch_unit(mlps, K, inputs):
    """inputs(i, mlp) -> list of (x, idx). Returns (elements compared, elements that differ)."""
    n = bad = 0
    was = K.FLAGS.get("X"), K.FLAGS.get("V")
    for i, mlp in enumerate(mlps):
        sw = mlp.switch_mlp
        for x, idx in inputs(i, mlp):
            K.FLAGS["V"] = x.shape[1] > 1
            K.FLAGS["X"] = False
            ref = sw(x, idx)
            K.FLAGS["X"] = True
            assert K._x_ok(sw, x, idx), f"MoE block {i} not eligible for stage X"
            got = sw(x, idx)
            mx.eval(ref, got)
            assert ref.shape == got.shape and ref.dtype == got.dtype, (ref.shape, got.shape, ref.dtype, got.dtype)
            bad += int((ref.astype(mx.float32) != got.astype(mx.float32)).sum().item())
            n += ref.size
    K.FLAGS["X"], K.FLAGS["V"] = was
    return n, bad


def main():
    import qwen4_kernels as K
    ok = True
    for gs in (64, 32):
        model = make(hidden=1024, moe=512, expert_gs=gs)
        mx.random.seed(1)
        ids = [int(x) for x in mx.random.randint(2, 10_000, (40,)).tolist()]
        _, _, bt = run(model, ids)
        print(f"expert group size {gs}:",
              K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True))
        mlps = [l.mlp for l in model.model.layers]

        def rnd(i, mlp):
            out = []
            for S in (1, 3):
                mx.random.seed(700 + 13 * i + S)
                x = (mx.random.normal((1, S, 1024)) * 2).astype(mx.bfloat16)
                idx = mx.random.randint(0, mlp.switch_mlp.down_proj.weight.shape[0], (1, S, mlp.top_k)).astype(mx.uint32)
                out.append((x, idx))
            return out

        n, bad = switch_unit(mlps, K, rnd)
        print(f"1. expert kernels vs gather_qmm path: {bad} of {n} elements differ")
        ok &= bad == 0 and n > 0

        gu, dn = K._XGU_SRC, K._XDN_SRC
        muts = {"gate|up: scales of the next group": ("gu", "sc[row * (D / GSU) + g]", "sc[row * (D / GSU) + (g + 1) % (D / GSU)]"),
                "gate|up: bias term dropped": ("gu", " + sum * static_cast<float>(bi[row * (D / GSU) + g])", ""),
                "gate|up: sigmoid of the up row": ("gu", "SigmoidOp{}(gb)", "SigmoidOp{}(ub)"),
                "gate|up: second block reads the first": ("gu", "+ b * 64 + lane * 2", "+ lane * 2"),
                "down: one nibble mask short a bit": ("dn", "(ws[i] & 0x0f00)", "(ws[i] & 0x0e00)"),
                "down: the other pick's expert": ("dn", "const uint e = idx[k];", "const uint e = idx[k ^ 1];")}
        for name, (which, old, new) in muts.items():
            src = gu if which == "gu" else dn
            assert old in src, name
            K._XGU_SRC, K._XDN_SRC = (src.replace(old, new), dn) if which == "gu" else (gu, src.replace(old, new))
            K._x_kernels.clear()
            _, bad2 = switch_unit(mlps, K, rnd)
            print(f"2. mutation '{name}': {bad2} of {n} differ -> {'seen' if bad2 > 0 else 'MISSED'}")
            ok &= bad2 > 0
        K._XGU_SRC, K._XDN_SRC = gu, dn
        K._x_kernels.clear()

        K.FLAGS["X"] = False
        base = forced(model, ids, bt)
        K.FLAGS["X"] = True
        got = forced(model, ids, bt)
        dd = [float(mx.abs(x - y).max().item()) for x, y in zip(base, got)]
        print(f"3. stage X on vs off, teacher-forced: {sum(x == 0 for x in dd)}/{len(dd)} steps bitwise equal, "
              f"max|logit diff| {max(dd):.3g}")
        ok &= max(dd) == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
