"""Stage E (router logits kernel) on the real weights of Qwen4-35B-A3B.

python check_router_real.py MODEL_DIR

1. Unit: the input each of the 40 MoE blocks sees during real decode steps (16 steps at a 256-token context),
   stock router ops vs the kernel: how many routings pick a different set of 8 experts, and how far apart the
   routing weights are. Also on random inputs, S = 1 and 3.
2. End to end: the same 16 teacher-forced steps with E on vs off: largest logit difference and top-1 agreement.
   (kl_check.py gives the KL against stock next to stock's own float noise.)
Writes results/check_router_real.json.
"""
import json, pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_mtp as M  # noqa: E402
import qwen4_tok  # noqa: E402
from test_router_tiny import route_unit  # noqa: E402

N_CTX, N_STEP = 256, 16


def main():
    model, tok = qwen4_tok.load(sys.argv[1])
    print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True), flush=True)
    ids = tok.encode((HERE / "prompt_text.txt").read_text())
    prompt, cont = ids[:N_CTX], ids[N_CTX:N_CTX + N_STEP]
    mlps = [l.mlp for l in model.model.layers]
    out = {}

    def decode(E, spy=None):
        K.FLAGS["E"] = E
        cache = model.make_cache()
        mx.eval(model(mx.array([prompt]), cache=cache), M.cache_arrays(cache))
        outs = []
        for t in cont:
            if spy is not None:
                spy.append({})
            o = model(mx.array([[t]]), cache=cache)[0, -1].astype(mx.float32)
            mx.eval(o, M.cache_arrays(cache), *(list(spy[-1].values()) if spy else []))
            outs.append(o)
        return outs

    # Record what each MoE block sees.
    seen = []
    orig_moe = K._moe_inject

    def spy_moe(moe, x, h, inject):
        seen[-1][id(moe)] = x
        return orig_moe(moe, x, h, inject)

    K._moe_inject = spy_moe
    base = decode(False, spy=seen)
    K._moe_inject = orig_moe
    assert all(len(s) == len(mlps) for s in seen), [len(s) for s in seen]

    mx.random.seed(3)

    def rnd(i, mlp):
        return [(mx.random.normal((1, S, mlp.gate.weight.shape[1])) * 0.5).astype(mx.bfloat16) for S in (1, 3)]

    for label, inputs in (("real decode inputs", lambda i, mlp: [s[id(mlp)] for s in seen]), ("random inputs", rnd)):
        n, bad, wd = route_unit(mlps, K, inputs)
        out[label] = {"routings": n, "expert_set_differs": bad, "max_weight_diff": wd}
        print(f"1. {label}: {bad} of {n} routings pick a different expert set; max|weight diff| {wd:.2g}", flush=True)

    got = decode(True)
    scale = float(mx.abs(base[0]).max().item())
    d = max(float(mx.abs(x - y).max().item()) for x, y in zip(base, got))
    top = sum(int(mx.argmax(x).item()) == int(mx.argmax(y).item()) for x, y in zip(base, got))
    out["E_on_vs_off"] = {"max_logit_diff": d, "logit_scale": scale, "top1_same": top, "steps": N_STEP}
    print(f"2. stage E on vs off: max|logit diff| {d:.3g} (logit scale {scale:.3g}); top-1 same {top}/{N_STEP}",
          flush=True)
    (HERE / "results" / "check_router_real.json").write_text(json.dumps(out, indent=2))
    ok = out["real decode inputs"]["max_weight_diff"] < 1e-3
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
