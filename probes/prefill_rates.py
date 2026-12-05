"""How fast the stock batched matmuls of prefill run alone, on the real shapes, against plain float matmuls.

python probes/prefill_rates.py [--tokens 512 2048] [--reps 5]

Prefill's two big blocks are batched quantized matmuls: Gated DeltaNet's fused in-proj (12352 x 2048, 8-bit g64)
and out-proj (2048 x 4096, 8-bit g64) through mlx's qmm_t, and the experts' gate|up (1024 x 2048) and down
(2048 x 512), 4-bit g64, through gather_qmm with rows sorted by expert. This times each one alone on random
weights of those shapes, and the same product as a plain matmul on the dequantized weight in bf16, float16 and
float32. The unit is multiply-adds per second (tokens x rows x cols / time): if the float matmul is much faster,
the quantized kernels leave room; if it is the same, the room is in the float block multiply itself.

Routing for the expert rows is uniform random (8 different experts per token), so every expert gets about
tokens / 32 rows. Real routing is more skewed; prefill_profile.py measures the real thing.
"""
import argparse, statistics, time

import mlx.core as mx


def timeit(fn, reps):
    mx.eval(fn())
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def report(name, secs, macs):
    print(f"  {name:34s} {secs * 1e3:8.1f} ms   {macs / secs / 1e12:5.2f}e12 multiply-adds/s", flush=True)


def dense(S, N, K, bits, reps):
    """x [S, K] @ W [N, K]^T"""
    w = mx.random.normal((N, K)) * 0.02
    wq, sc, bi = mx.quantize(w, group_size=64, bits=bits)
    wd = mx.dequantize(wq, sc, bi, group_size=64, bits=bits)
    x = mx.random.normal((1, S, K)).astype(mx.bfloat16)
    mx.eval(wq, sc, bi, wd, x)
    macs = S * N * K
    print(f"dense {N} x {K}, {bits}-bit g64, {S} tokens", flush=True)
    report("quantized_matmul, bf16 x", timeit(lambda: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=bits), reps), macs)
    for dt in (mx.bfloat16, mx.float16, mx.float32):
        xd, wt = x.astype(dt), wd.astype(dt).T
        mx.eval(xd, wt)
        report(f"matmul, {str(dt).split('.')[-1]}", timeit(lambda: xd @ wt, reps), macs)
    report("dequantize the weight (one pass)", timeit(lambda: mx.dequantize(wq, sc, bi, group_size=64, bits=bits), reps), macs)


def experts(S, E, k, N, K, reps):
    """S tokens, k experts each out of E; every (token, expert) row x [K] @ W[e] [N, K]^T, rows sorted by expert"""
    w = mx.random.normal((E, N, K)) * 0.02
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    wd = mx.dequantize(wq, sc, bi, group_size=64, bits=4)
    idx = mx.argsort(mx.random.uniform(shape=(S, E)), axis=-1)[:, :k].astype(mx.uint32).reshape(-1)
    idx = mx.sort(idx)
    x = mx.random.normal((S * k, 1, K)).astype(mx.bfloat16)
    mx.eval(wq, sc, bi, wd, idx, x)
    macs = S * k * N * K
    print(f"experts {E} x {N} x {K}, 4-bit g64, {S} tokens x {k}", flush=True)
    report("gather_qmm sorted, bf16 x", timeit(lambda: mx.gather_qmm(x, wq, sc, bi, rhs_indices=idx, transpose=True, group_size=64, bits=4, sorted_indices=True), reps), macs)
    for dt in (mx.bfloat16, mx.float16, mx.float32):
        xd, wt = x.astype(dt), wd.astype(dt).swapaxes(-1, -2)
        mx.eval(xd, wt)
        report(f"gather_mm sorted, {str(dt).split('.')[-1]}", timeit(lambda: mx.gather_mm(xd, wt, rhs_indices=idx, sorted_indices=True), reps), macs)
    report("dequantize all experts (one pass)", timeit(lambda: mx.dequantize(wq, sc, bi, group_size=64, bits=4), reps), macs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="*", default=[512, 2048])
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    mx.set_cache_limit(2 << 30)
    mx.random.seed(0)
    for S in a.tokens:
        dense(S, 12352, 2048, 8, a.reps)
        dense(S, 2048, 4096, 8, a.reps)
        experts(S, 256, 8, 1024, 2048, a.reps)
        experts(S, 256, 8, 2048, 512, a.reps)


if __name__ == "__main__":
    main()
