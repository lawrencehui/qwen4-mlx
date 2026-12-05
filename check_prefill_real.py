"""Stage Q on the real weights: is dequantize + mlx's float matmul bitwise mx.quantized_matmul for every dense
weight shape a prompt chunk meets, at every row count q_ok() accepts?

python check_prefill_real.py MODEL_DIR [--rows 300 512 ..] [--out NAME]

For each distinct dense weight shape (the linears patch() hands to stage Q and the fused projections) and each
row count: where q_ok() accepts the call, the two results must be equal bit for bit (exit status 1 if any is
not). Where q_ok() refuses for a split sum (mlx's two matmuls each partition K for small outputs, by different
rules), the line shows whether the results really differ, so the rule can be seen to be needed and not too wide.
The default row counts sit on both sides of every threshold in q_ok(). Writes results/<NAME>.json.

Stage Y (the experts) is not bitwise: probes/expert_lab.py --stage-y measures it and the stock path against a
float32 reference on real layers, kl_check_prefill.py measures the output distribution.
"""
import argparse, json, pathlib, sys

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K  # noqa: E402
import qwen4_prefill as PF  # noqa: E402
import qwen4_tok  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--rows", type=int, nargs="*", default=None)
    ap.add_argument("--out", default="check_prefill_real")
    a = ap.parse_args()
    model, _ = qwen4_tok.load(a.model)
    done = K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
                   Y=True, Q=True)
    print(done, flush=True)
    mx.set_cache_limit(2 << 30)
    mx.random.seed(7)
    sites = K._q_sites(model)
    out, bad = {"patch": {k: (v if isinstance(v, (bool, int)) else str(v)) for k, v in done.items()}, "sites": {}}, 0
    for w, sc, bi, gs, bits in sorted(sites, key=lambda t: -t[0].size):
        N, Kd = w.shape[0], w.shape[1] * 32 // bits
        m0 = PF.q_min_rows(N, Kd)
        if m0 is None:
            print(f"weight {N:6d} x {Kd:5d}  {bits}-bit g{gs}  never eligible (one output, or over the size cap)", flush=True)
            continue
        rows = a.rows or sorted({64, 128, 255, 256, 257, 300, 384, 500, 512, 513, 640, 777, 1000, 1024, 1025, 1500,
                                 1920, 1921, 2000, 2047, 2048, 2049, 3000, 4096, m0 - 1, m0, m0 + 1, m0 + 15, m0 + 16,
                                 m0 + 31, m0 + 32})
        eq_ok, eq_no, res = 0, [], {}
        for M in rows:
            x = (mx.random.normal((1, M, Kd)) * 0.7).astype(mx.bfloat16)
            ok = PF.q_ok(x, w, sc, bi, gs, bits)
            y = PF.q_mm(x, w, sc, bi, gs, bits)
            z = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=bits)
            mx.eval(y, z)
            same = bool(mx.array_equal(y.view(mx.uint16), z.view(mx.uint16)).item())
            res[M] = {"q_ok": ok, "bitwise": same}
            if ok:
                eq_ok += same
                bad += not same
                if not same:
                    print(f"  NOT BITWISE where q_ok(): weight {N} x {Kd}, {M} rows", flush=True)
            elif M >= PF.Q_MIN_ROWS:
                eq_no.append((M, same))
            del x, y, z
        n_ok = sum(1 for r in res.values() if r["q_ok"])
        refused = ", ".join(f"{M} {'equal' if s else 'differs'}" for M, s in eq_no) or "none"
        print(f"weight {N:6d} x {Kd:5d}  {bits}-bit g{gs}  smallest eligible rows {m0:5d}  bitwise {eq_ok}/{n_ok} "
              f"eligible row counts; refused from {PF.Q_MIN_ROWS} rows up: {refused}", flush=True)
        out["sites"][f"{N}x{Kd}_{bits}bit_g{gs}"] = {"min_rows": m0, "rows": res}
        mx.clear_cache()
    out["not_bitwise"] = bad
    (HERE / "results" / f"{a.out}.json").write_text(json.dumps(out, indent=2))
    print("stage Q:", "bitwise at every eligible row count" if not bad else f"{bad} eligible calls NOT bitwise", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
