"""Stages S and D (the shared expert, the experts' down projections and the MoE combine + inject in the expert
kernels' launches) on a tiny random Qwen4: test_expert_tiny's model (hidden 1024, expert hidden 512, 4-bit experts
in groups of 64) with the shared expert quantized as the real model's (8-bit, groups of 128; its gate 8-bit, groups
of 64). The shared gate|up kernel runs 4 of mlx's 256-value blocks, the shared down projection 2 (8 and 2 in the
real model).

Both stages are bitwise at one token: they do mlx's qmv_fast sums in mlx's order and stage B's combine. All stages
are patched once; S and D are then switched with qwen4_kernels.FLAGS.

1. Unit: every MoE block, h + inject * moe(x) on random x, h and inject at one token, for S, D and S + D,
   against the same call with X, S and D off (gather_qmm + stage B, itself bitwise stock in test_port_tiny).
   No element may differ. At three tokens (verify mode) the call must fall back and still be bitwise.
2. Mutations of the two kernels must each change the output of check 1.
3. End to end, teacher-forced, S + D on vs X, S and D off: every step's logits bitwise equal.
"""
import pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_port_tiny import run  # noqa: E402
from test_mixer_tiny import make, forced  # noqa: E402

ALL = dict(F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True, S=True, D=True)


def moe_unit(mlps, K, inputs, flags):
    """inputs(i, mlp) -> list of (x, h, inject). Returns (elements compared, elements that differ) between the
    call with `flags` set and the call with X, S and D off."""
    n = bad = 0
    was = {k: K.FLAGS.get(k) for k in "XSDV"}
    for i, mlp in enumerate(mlps):
        for x, h, inj in inputs(i, mlp):
            K.FLAGS["V"] = x.shape[1] > 1
            K.FLAGS.update(X=False, S=False, D=False)
            ref = K._moe_inject(mlp, x, h, inj)
            K.FLAGS.update(X=True, **flags)
            assert K._s_static(mlp) and K._x_static(mlp.switch_mlp), f"MoE block {i} not eligible for stages S and D"
            got = K._moe_inject(mlp, x, h, inj)
            mx.eval(ref, got)
            assert ref.shape == got.shape and ref.dtype == got.dtype, (ref.shape, got.shape, ref.dtype, got.dtype)
            bad += int((ref.astype(mx.float32) != got.astype(mx.float32)).sum().item())
            n += ref.size
    K.FLAGS.update(was)
    return n, bad


def inputs_for(D, HC, tokens):
    def rnd(i, mlp):
        out = []
        for S in tokens:
            mx.random.seed(900 + 17 * i + S)
            x = (mx.random.normal((1, S, D)) * 2).astype(mx.bfloat16)
            h = (mx.random.normal((1, S, HC * D)) * 3).astype(mx.bfloat16)
            inj = (mx.random.normal((1, S, HC)) * 1.5).astype(mx.bfloat16)
            out.append((x, h, inj))
        return out
    return rnd


def main():
    import qwen4_kernels as K
    ok = True
    model = make(hidden=1024, moe=512, expert_gs=64, shared8=True)
    mx.random.seed(1)
    ids = [int(x) for x in mx.random.randint(2, 10_000, (40,)).tolist()]
    _, _, bt = run(model, ids)
    print(K.patch(model, **ALL))
    mlps = [l.mlp for l in model.model.layers]
    one, three = inputs_for(1024, 4, (1,)), inputs_for(1024, 4, (3,))

    for name, flags in (("S", dict(S=True, D=False)), ("D", dict(S=False, D=True)), ("S + D", dict(S=True, D=True))):
        n, bad = moe_unit(mlps, K, one, flags)
        print(f"1. stage {name} vs gather_qmm + stage B, one token: {bad} of {n} elements differ")
        ok &= bad == 0 and n > 0
    n3, bad = moe_unit(mlps, K, three, dict(S=True, D=True))
    print(f"1. three tokens (verify mode, falls back to stage X + B): {bad} of {n3} elements differ")
    ok &= bad == 0 and n3 > 0

    sgu, xdc = K._SGU_SRC, K._XDC_SRC
    muts = {"SGU: scales of the next group": ("sgu", "sc[row * (D / GSS) + off / GSS]) * accum", "sc[row * (D / GSS) + (off / GSS + 1) % (D / GSS)]) * accum"),
            "SGU: bias term dropped": ("sgu", " + sum * static_cast<float>(bi[row * (D / GSS) + off / GSS])", ""),
            "SGU: sigmoid of the up row": ("sgu", "SigmoidOp{}(gb)", "SigmoidOp{}(ub)"),
            "SGU: logit bias of the next group": ("sgu", "gbi[off / GSL]", "gbi[(off / GSL + 1) % (D / GSL)]"),
            "SGU: logit reads the first block only": ("sgu", "(const device uint8_t*)gw + off;", "(const device uint8_t*)gw + lane * 8;"),
            "XDC: shared down, bias dropped": ("xdc", " + sum * static_cast<float>(sbi[row * (HS / GSO) + off / GSO])", ""),
            "XDC: shared down, second block reads the first": ("xdc", "(const device uint8_t*)sw + row * HS + off;", "(const device uint8_t*)sw + row * HS + lane * 8;"),
            "XDC: expert down, one nibble mask short a bit": ("xdc", "(ws[i] & 0x0f00)", "(ws[i] & 0x0e00)"),
            "XDC: the other pick's routing weight": ("xdc", "rw[r * K + p]", "rw[r * K + (p ^ 1)]"),
            "XDC: shared term not gated": ("xdc", "sgm * part[K * RD + lane]", "part[K * RD + lane]"),
            "XDC: expert sum not rounded to bf16": ("xdc", "const float o = static_cast<float>(static_cast<bfloat16_t>(acc));", "const float o = acc;"),
            "XDC: stream 0's inject for every stream": ("xdc", "inj[r * HC + t]", "inj[r * HC]")}
    for name, (which, old, new) in muts.items():
        src = sgu if which == "sgu" else xdc
        assert old in src, name
        K._SGU_SRC, K._XDC_SRC = (src.replace(old, new), xdc) if which == "sgu" else (sgu, src.replace(old, new))
        K._s_kernels.clear()
        _, bad2 = moe_unit(mlps, K, one, dict(S=True, D=True))
        print(f"2. mutation '{name}': {bad2} of {n} differ -> {'seen' if bad2 > 0 else 'MISSED'}")
        ok &= bad2 > 0
    K._SGU_SRC, K._XDC_SRC = sgu, xdc
    K._s_kernels.clear()

    K.FLAGS.update(X=False, S=False, D=False)
    base = forced(model, ids, bt)
    K.FLAGS.update(X=True, S=True, D=True)
    got = forced(model, ids, bt)
    dd = [float(mx.abs(x - y).max().item()) for x, y in zip(base, got)]
    print(f"3. stages X + S + D on vs off, teacher-forced: {sum(x == 0 for x in dd)}/{len(dd)} steps bitwise equal, "
          f"max|logit diff| {max(dd):.3g}")
    ok &= max(dd) == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
