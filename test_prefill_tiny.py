"""The prefill stages on a tiny random Qwen4 (test_mixer_tiny's model with hidden size 1024 and expert hidden
size 512, 8 experts, 2 picks) and on synthetic weights. Expert quantization groups of 64 (the real model's) and 32.

Stage Q is bitwise (dequantize + mlx's float matmul where q_ok() accepts the call):
1. Synthetic weights of four shapes, at the smallest row count q_ok() accepts and three more: every element
   equal to mx.quantized_matmul. q_ok() must refuse one output, too few rows, a float32 input and the calls
   where one of mlx's matmuls splits its sum, and at least one refused call must really differ (so the
   comparison is seen to be able to fail and the rule to be needed).
2. A 300-token prompt forward on the tiny model, Q on vs off: logits bitwise equal, and stage Q must have run
   (the call count is printed: a test that never reaches q_mm proves nothing). Then 8 decode steps, bitwise.

Stage Y is float (other summation order than the stock path, weights not rounded to bf16 first):
3. Unit: every MoE block's SwitchGLU on two routing patterns that between them have an expert with no rows, one
   with 1 to 8, one with 9 to 16 and one with several tiles and a partial one. Stage Y vs the stock sorted path:
   mean abs diff / mean abs under Y_TOL, and stage Y's error against a float32 reference (float32 weights from
   the stored scales, float32 sums) no more than 1.25 x the stock path's.
4. Mutations of the kernels must each push check 3's difference over Y_TOL.
5. A 96-token prompt forward, Y on vs off: logits within E2E_TOL (mean abs diff / mean abs).
"""
import pathlib, sys

import mlx.core as mx
import mlx.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_mixer_tiny import make  # noqa: E402

Y_TOL = 1e-2     # measured 4.3e-3 on this model (3.3e-3 to 3.8e-3 on the real layers); mutations give 0.19 and up
E2E_TOL = 5e-2   # measured 2.4e-2: random weights, 8 layers, logits near noise


def rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).mean() / mx.abs(b).mean()).item()


def q_unit(PF):
    ok, n, bad = True, 0, 0
    for N, Kd, bits, gs in ((1056, 512, 8, 64), (2048, 4096, 8, 64), (544, 2048, 4, 32), (4160, 256, 8, 128)):
        mx.random.seed(N + Kd)
        w, sc, bi = mx.quantize(mx.random.normal((N, Kd)) * 0.02, group_size=gs, bits=bits)
        sc, bi = sc.astype(mx.bfloat16), bi.astype(mx.bfloat16)
        m0 = PF.q_min_rows(N, Kd)
        for M in (m0, m0 + 37, max(700, m0 + 80), max(1100, m0 + 200)):
            x = mx.random.normal((1, M, Kd)).astype(mx.bfloat16)
            assert PF.q_ok(x, w, sc, bi, gs, bits), (N, Kd, M)
            a = PF.q_mm(x, w, sc, bi, gs, bits)
            b = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=bits)
            mx.eval(a, b)
            n += a.size
            bad += int((a.view(mx.uint16) != b.view(mx.uint16)).sum().item())
    print(f"1. stage Q vs mx.quantized_matmul, synthetic weights: {bad} of {n} elements differ")
    ok &= bad == 0 and n > 0
    refused, differs = 0, 0
    for N, Kd, M, dt, why in ((1, 2048, 9000, mx.bfloat16, "one output"), (1056, 512, 255, mx.bfloat16, "too few rows"),
                              (1056, 512, 400, mx.float32, "float32 input"),
                              (2048, 4096, 256, mx.bfloat16, "float matmul splits its sum"),
                              (1024, 2048, 512, mx.bfloat16, "float matmul splits its sum"),
                              (260, 8192, 512, mx.bfloat16, "float matmul splits its sum"),
                              (288, 512, 256, mx.bfloat16, "quantized matmul splits its sum")):
        mx.random.seed(N + Kd + M)
        w, sc, bi = mx.quantize(mx.random.normal((N, Kd)) * 0.02, group_size=64, bits=8)
        sc, bi = sc.astype(mx.bfloat16), bi.astype(mx.bfloat16)
        x = mx.random.normal((1, M, Kd)).astype(dt)
        no = not PF.q_ok(x, w, sc, bi, 64, 8)
        refused += no
        note = ""
        if "splits" in why:
            a = PF.q_mm(x, w, sc, bi, 64, 8)
            b = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=64, bits=8)
            mx.eval(a, b)
            d = int((a.view(mx.uint16) != b.view(mx.uint16)).sum().item())
            differs += d > 0
            note = f", {d} of {a.size} elements would differ"
        print(f"   {N} x {Kd}, {M} rows ({why}): {'refused' if no else 'ACCEPTED'}{note}")
        ok &= no
    print(f"   refused {refused}/7; of the 4 split-sum calls, {differs} really differ")
    ok &= differs >= 1
    return ok


def q_model(model, K, PF, ids):
    calls = []
    orig = PF.q_mm

    def counted(x, w, *a):
        calls.append((x.shape[1], w.shape[0], x.shape[2]))
        return orig(x, w, *a)

    def fwd():
        cache = model.make_cache()
        outs = [model(mx.array([ids]), cache=cache)]
        for t in ids[:8]:
            outs.append(model(mx.array([[t]]), cache=cache))
        mx.eval(outs)
        return outs

    was = K.FLAGS["Q"], K.FLAGS["Y"]
    K.FLAGS["Y"] = False
    K.FLAGS["Q"] = False
    base = fwd()
    K.FLAGS["Q"] = True
    PF.q_mm = counted
    got = fwd()
    PF.q_mm = orig
    K.FLAGS["Q"], K.FLAGS["Y"] = was
    same = [bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()) for a, b in zip(base, got)]
    shapes = sorted({(n, k) for _, n, k in calls})
    print(f"2. stage Q on vs off, {len(ids)}-token prompt + 8 decode steps: prompt logits "
          f"{'bitwise equal' if same[0] else 'DIFFER'}, {sum(same[1:])}/8 steps bitwise equal; "
          f"stage Q ran {len(calls)} matmuls on weights {shapes}")
    return all(same) and len(calls) > 0


def reference(sw, x, idx):
    """SwitchGLU in float32 on float32 weights from the stored scales: [1, S, P, D]."""
    f, d = sw._fused_gu, sw.down_proj
    E = d.weight.shape[0]

    def deq(w, s, b, gs):
        out = mx.dequantize(w.reshape(-1, w.shape[-1]), s.reshape(-1, s.shape[-1]).astype(mx.float32),
                            b.reshape(-1, b.shape[-1]).astype(mx.float32), group_size=gs, bits=4)
        assert out.dtype == mx.float32
        return out.reshape(E, -1, out.shape[-1])

    wgu, wd = deq(f["w"], f["s"], f["b"], f["gs"]), deq(d.weight, d.scales, d.biases, d.group_size)
    H = wd.shape[-1]
    xf = x[0].astype(mx.float32)
    gu = (wgu[idx[0]] @ xf[:, None, :, None])[..., 0]            # [S, P, 2H]
    act = nn.silu(gu[..., :H]) * gu[..., H:]
    return (wd[idx[0]] @ act[..., None])[..., 0][None]           # [1, S, P, D]


def patterns(i, E, P):
    """Two routing patterns: uniform over all experts, and a busy / idle / light mix."""
    mx.random.seed(900 + i)
    xa = (mx.random.normal((1, 48, 1024)) * 2).astype(mx.bfloat16)
    ia = mx.random.randint(0, E, (1, 48, P)).astype(mx.uint32)
    xb = (mx.random.normal((1, 64, 1024)) * 2).astype(mx.bfloat16)
    busy = mx.full((1, 64, 1), 3, dtype=mx.uint32)                               # expert 3: 64 rows + strays
    other = mx.array([[[(0, 1, 2, 4, 6, 7)[(7 * t) % 6] if t < 23 else 4] for t in range(64)]], dtype=mx.uint32)
    ib = mx.concatenate([busy, other], axis=-1)                                  # expert 5: none
    return [(xa, ia), (xb, ib)]


def y_unit(mlps, K, PF, check_ref):
    worst, n, counts = 0.0, 0, set()
    worst_ratio = 0.0
    was = K.FLAGS["Y"]
    for i, mlp in enumerate(mlps):
        sw = mlp.switch_mlp
        E = sw.down_proj.weight.shape[0]
        for x, idx in patterns(i, E, mlp.top_k):
            K.FLAGS["Y"] = False
            ref = sw(x, idx)
            K.FLAGS["Y"] = True
            assert PF.y_ok(sw, x, idx), f"MoE block {i} not eligible for stage Y"
            got = sw(x, idx)
            mx.eval(ref, got)
            assert ref.shape == got.shape and ref.dtype == got.dtype, (ref.shape, got.shape, ref.dtype, got.dtype)
            worst = max(worst, rel(got, ref))
            n += ref.size
            counts |= {int(c) for c in mx.array([int((idx == e).sum().item()) for e in range(E)]).tolist()}
            if check_ref:
                r32 = reference(sw, x, idx)
                worst_ratio = max(worst_ratio, rel(got, r32) / rel(ref, r32))
    K.FLAGS["Y"] = was
    return worst, n, counts, worst_ratio


def main():
    import qwen4_kernels as K
    import qwen4_prefill as PF
    ok = q_unit(PF)
    for gs in (64, 32):
        model = make(hidden=1024, moe=512, expert_gs=gs)
        done = K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                       Y=True, Q=True)
        print(f"expert group size {gs}:", done)
        ok &= bool(done["Y"]) and bool(done["Q"])
        K.FLAGS["V"] = False
        mx.random.seed(1)
        ids = [int(x) for x in mx.random.randint(2, 10_000, (300,)).tolist()]
        ok &= q_model(model, K, PF, ids)

        mlps = [l.mlp for l in model.model.layers]
        worst, n, counts, ratio = y_unit(mlps, K, PF, True)
        cover = (0 in counts, any(1 <= c <= 8 for c in counts), any(9 <= c <= 16 for c in counts),
                 any(c > 16 and c % 16 for c in counts))
        print(f"3. stage Y vs the stock sorted path, {n} elements: worst mean abs diff / mean abs {worst:.2e} "
              f"(tolerance {Y_TOL:.0e}); error vs float32 reference at most {ratio:.2f} x stock's; rows per expert "
              f"cover none / 1-8 / 9-16 / several tiles: {cover}")
        ok &= worst < Y_TOL and n > 0 and ratio <= 1.25 and all(cover)

        gu, dn = PF._YGU_SRC, PF._YDN_SRC
        muts = {"scales of the next group": ("both", "+ k / GS;\n      scl[t]", "+ (k / GS + 1) % row_scales;\n      scl[t]"),
                "bias term dropped": ("both", "fma(float(v.x), scl[t], bsl[t])", "(float(v.x) * scl[t])"),
                "one nibble mask short a bit": ("both", "0x000f000f", "0x000e000f"),
                "rows 9 to 16 of a tile left out": ("both", "if (rows > 8) {", "if (rows > 99) {"),
                "the next expert's weights": ("both", "int64_t(group) * N", "int64_t((group + 1) % E) * N"),
                "gate|up: sigmoid of the up row": ("gu", "SigmoidOp{}(gb)", "SigmoidOp{}(ub)"),
                "gate|up: every row reads the tile's first token": ("gu", "x + int64_t(src[mt][j]) * K", "x + int64_t(src[0][0]) * K"),
                "down: rows left in sorted order": ("dn", "out + int64_t(src[mt][j]) * N", "out + int64_t(row + 8 * mt + fn + j) * N")}
        for name, (which, old, new) in muts.items():
            g2, d2 = gu, dn
            if which in ("both", "gu"):
                assert old in gu, name
                g2 = gu.replace(old, new)
            if which in ("both", "dn"):
                assert old in dn, name
                d2 = dn.replace(old, new)
            PF._YGU_SRC, PF._YDN_SRC = g2, d2
            PF._kern.clear()
            w2, _, _, _ = y_unit(mlps, K, PF, False)
            print(f"4. mutation '{name}': {w2:.2e} -> {'seen' if w2 > Y_TOL else 'MISSED'}")
            ok &= w2 > Y_TOL
        PF._YGU_SRC, PF._YDN_SRC = gu, dn
        PF._kern.clear()

        K.FLAGS["Q"] = False
        outs = []
        for y in (False, True):
            K.FLAGS["Y"] = y
            o = model(mx.array([ids[:96]]), cache=model.make_cache())
            mx.eval(o)
            outs.append(o)
        K.FLAGS["Y"] = K.FLAGS["Q"] = True
        d = rel(outs[1], outs[0])
        print(f"5. stage Y on vs off, 96-token prompt: logits mean abs diff / mean abs {d:.2e} (tolerance {E2E_TOL:.0e})")
        ok &= 0 < d < E2E_TOL
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
