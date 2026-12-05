"""Stages X, S and D (the MoE block's matmuls, SwiGLUs, combine and inject as three direct kernels) on the real
weights of Qwen4-35B-A3B. All three are bitwise on the tiny-model tests; this checks the real shapes and bytes.

python check_moe_real.py MODEL_DIR

1. Unit: what each of the 40 MoE blocks sees during real decode steps (16 steps at a 256-token context: its
   input x, the hyper state h and the inject gains), h + inject * moe(x) with the kernels vs with X, S and D off
   (mlx's gather_qmm and quantized_matmul + stage B's combine). Elements that differ, for X alone, X + S, X + D
   and X + S + D. Must be 0. Also on random inputs at 3 and 8 tokens (MTP verify mode), where stage X runs and
   S and D fall back.
2. End to end: the same 16 teacher-forced steps, X + S + D on vs off: every step's logits must be bitwise equal.
Writes results/check_moe_real.json.
"""
import json, pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402
from test_shared_tiny import ALL, inputs_for, moe_unit  # noqa: E402

N_CTX, N_STEP = 256, 16


def main():
    model, tok = qwen4_tok.load(sys.argv[1])
    print(K.patch(model, **ALL), flush=True)
    ids = tok.encode((HERE / "prompt_text.txt").read_text())
    prompt, cont = ids[:N_CTX], ids[N_CTX:N_CTX + N_STEP]
    mlps = [l.mlp for l in model.model.layers]
    out = {}

    def decode(on, spy=None):
        K.FLAGS.update(X=on, S=on, D=on)
        cache = model.make_cache()
        mx.eval(model(mx.array([prompt]), cache=cache), M.cache_arrays(cache))
        outs = []
        for t in cont:
            if spy is not None:
                spy.append({})
            o = model(mx.array([[t]]), cache=cache)[0, -1].astype(mx.float32)
            mx.eval(o, M.cache_arrays(cache), *([a for v in spy[-1].values() for a in v] if spy else []))
            outs.append(o)
        return outs

    seen = []
    orig_moe = K._moe_inject

    def spy_moe(moe, x, h, inject):
        if seen and x.shape[1] == 1:
            seen[-1][id(moe)] = (x, h, inject)
        return orig_moe(moe, x, h, inject)

    K._moe_inject = spy_moe
    base = decode(False, spy=seen)
    K._moe_inject = orig_moe
    assert all(len(s) == len(mlps) for s in seen), [len(s) for s in seen]

    real = lambda i, mlp: [s[id(mlp)] for s in seen]  # noqa: E731
    ok = True
    for name, flags in (("X", dict(S=False, D=False)), ("X + S", dict(S=True, D=False)),
                        ("X + D", dict(S=False, D=True)), ("X + S + D", dict(S=True, D=True))):
        n, bad = moe_unit(mlps, K, real, flags)
        out[name] = {"elements": n, "differ": bad}
        print(f"1. stages {name} on real decode inputs ({len(mlps)} blocks x {N_STEP} steps): {bad} of {n} elements differ",
              flush=True)
        ok &= bad == 0 and n > 0

    D, HC = mlps[0].gate.weight.shape[1], model.model.layers[0].mlp_hyper_connection.hc
    n, bad = moe_unit(mlps, K, inputs_for(D, HC, (3, 8)), dict(S=True, D=True))
    out["verify_mode"] = {"elements": n, "differ": bad}
    print(f"1. verify mode (3 and 8 tokens, random inputs; stage X, with S and D falling back): {bad} of {n} elements differ",
          flush=True)
    ok &= bad == 0 and n > 0

    got = decode(True)
    dd = [float(mx.abs(x - y).max().item()) for x, y in zip(base, got)]
    out["on_vs_off"] = {"steps": N_STEP, "bitwise_equal_steps": sum(d == 0 for d in dd), "max_logit_diff": max(dd)}
    print(f"2. X + S + D on vs off, teacher-forced: {sum(d == 0 for d in dd)}/{N_STEP} steps bitwise equal, "
          f"max|logit diff| {max(dd):.3g}", flush=True)
    ok &= max(dd) == 0
    (HERE / "results" / "check_moe_real.json").write_text(json.dumps(out, indent=2))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
