"""The Gated DeltaNet recurrence over a prompt chunk: other thread layouts for mlx-lm's kernel, same bits.

python probes/gdn_lab.py [--tokens 2048] [--reps 7] [--layouts ...] [--tgy N]

mlx-lm's packed kernel (mlx_lm/kernels/gated_delta.py) gives each lane 32 state values of one value row, so a
lane loads 32 keys and 32 queries per token; four lanes own a row. Its sums are fixed by construction: chains of
4 neighbouring values, then a butterfly over the 32 chains of a row. Any layout that keeps those chains and that
butterfly gives the same bits. Layouts here (Dk = 128):

  stock      mlx-lm's packed kernel (4 lanes per row, 8 rows per simdgroup, 32 values in one array per lane)
  generic    mlx-lm's first kernel (32 lanes per row, 1 row per simdgroup, simd_sum)
  <L>x<R>    L lanes per row block, each lane holding 128 / L neighbouring key columns of R value rows, so
             32 / L * R rows per simdgroup. The lane keeps each row's values in an array of its own.
             4x1 is stock's layout, 32x1 is generic's with the butterfly written out.
  <L>x<R>s   the same with simd_sum for the butterfly (L = 32 only; the same tree on this GPU: checked here)
  <L>x<R>j   the same with all R rows of a lane in ONE array (what stock does)
  ...f       any of these with the queries and keys converted to float32 first (the cast is part of the timing)

Rows per simdgroup need not divide 128: the last simdgroup then skips the rows past the end.
Inputs are random with the model's shapes (16 key heads, 32 value heads, 128 x 128 state per head) and a random
initial state. Every layout is compared bitwise with stock (y and the final state) on two data sets it has not
run on before (an output row that was never written would otherwise show the last run's correct values), then
timed in rotation.
"""
import argparse, pathlib, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import qwen4_prefill as PF  # noqa: E402
from mlx_lm.kernels.gated_delta import gated_delta_kernel, gated_delta_kernel_unpacked  # noqa: E402


def run(layout, q, k, v, g, beta, state, tgy=None):
    if layout == "stock":
        return gated_delta_kernel(q, k, v, g, beta, state, None)
    if layout == "generic":
        return gated_delta_kernel_unpacked(q, k, v, g, beta, state, None)
    if layout.endswith("f"):  # queries and keys handed over as float32 (the same values)
        layout, q, k = layout[:-1], q.astype(mx.float32), k.astype(mx.float32)
    simd, joined = layout.endswith("s"), layout.endswith("j")
    Lr, R = (int(x) for x in layout.rstrip("sj").split("x"))
    return PF.t_recur(q, k, v, g, beta, state, Lr=Lr, R=R, simd=simd, joined=joined, tgy=tgy)


def data(T, seed=0, Hk=16, Hv=32, Dk=128, Dv=128):
    mx.random.seed(seed)
    q = mx.random.normal((1, T, Hk, Dk))
    k = mx.random.normal((1, T, Hk, Dk))
    q = (q / mx.linalg.norm(q, axis=-1, keepdims=True) * Dk ** -0.5).astype(mx.bfloat16)
    k = (k / mx.linalg.norm(k, axis=-1, keepdims=True)).astype(mx.bfloat16)
    v = mx.random.normal((1, T, Hv, Dv)).astype(mx.bfloat16)
    g = mx.random.uniform(0.85, 1.0, (1, T, Hv))
    beta = mx.random.uniform(0.0, 1.0, (1, T, Hv))
    st = mx.random.normal((1, Hv, Dv, Dk)) * 0.1
    mx.eval(q, k, v, g, beta, st)
    return q, k, v, g, beta, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--layouts", nargs="*", default=["stock", "generic", "4x1", "4x1j", "16x1", "16x2", "16x3",
                                                     "16x4", "32x4s", "32x6s", "32x8s", "8x2", "8x3", "8x4"])
    ap.add_argument("--tgy", type=int, default=None, help="threadgroup height (simdgroups per threadgroup)")
    a = ap.parse_args()
    d = data(a.tokens)
    checks = [data(a.tokens, seed=s) for s in (1, 2)]
    refs = [run("stock", *c) for c in checks]
    mx.eval(refs)
    ok = {}
    for lay in a.layouts:
        try:
            mx.eval(run(lay, *d, tgy=a.tgy))
            good = [True, True]
            for c, ref in zip(checks, refs):
                out = run(lay, *c, tgy=a.tgy)
                mx.eval(out)
                good[0] &= bool(mx.array_equal(out[0].view(mx.uint16), ref[0].view(mx.uint16)).item())
                good[1] &= bool(mx.array_equal(out[1].view(mx.uint32), ref[1].view(mx.uint32)).item())
                del out
        except Exception as e:
            print(f"{lay:8s} failed: {str(e).splitlines()[0][:300]}", flush=True)
            continue
        ok[lay] = tuple(good)
    ts = {lay: [] for lay in ok}
    names = list(ok)
    for rep in range(a.reps + 1):
        for lay in names[rep % len(names):] + names[:rep % len(names)]:
            t = time.perf_counter()
            mx.eval(run(lay, *d, tgy=a.tgy))
            if rep:
                ts[lay].append((time.perf_counter() - t) * 1e3)
    base = statistics.median(ts["stock"]) if "stock" in ts else None
    print(f"{a.tokens} tokens, median of {a.reps}:")
    for lay in names:
        m = statistics.median(ts[lay])
        print(f"  {lay:8s} {m:7.2f} ms  ({min(ts[lay]):.2f} to {max(ts[lay]):.2f})"
              + (f"  x{base / m:.2f} vs stock" if base else "")
              + f"   y bitwise {ok[lay][0]}, state bitwise {ok[lay][1]}", flush=True)


if __name__ == "__main__":
    main()
