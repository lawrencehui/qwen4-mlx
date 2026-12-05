"""mlx's quantized matmul rate against the number of rows, on one expert's shapes (4-bit g64, bf16).

python probes/rows_rate.py

mlx picks a kernel by row count (quantized.cpp, 2026-12-05): qmv below 3 rows, qmv_mma (weights read straight into
the block multiply, no threadgroup tile) for 3 to 16 rows on M1 to M4 GPUs, qmm_t (32 x 32 tiles) above. 64 calls
on different inputs are evaluated together, so the time is the kernels' and not the dispatch.
"""
import statistics, time

import mlx.core as mx

mx.random.seed(0)
for N, K in ((1024, 2048), (2048, 512)):
    w = mx.random.normal((N, K)) * 0.02
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    sc, bi = sc.astype(mx.bfloat16), bi.astype(mx.bfloat16)
    mx.eval(wq, sc, bi)
    print(f"{N} x {K}, 4-bit g64")
    for M in (1, 2, 3, 4, 6, 8, 12, 16, 17, 24, 32, 48, 64, 128, 256, 1024):
        reps = max(2, min(64, 4096 // M))
        xs = [mx.random.normal((M, K)).astype(mx.bfloat16) for _ in range(reps)]
        mx.eval(xs)
        f = lambda: [mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4) for x in xs]  # noqa: E731
        mx.eval(f())
        ts = []
        for _ in range(9):
            t = time.perf_counter()
            mx.eval(f())
            ts.append(time.perf_counter() - t)
        m = statistics.median(ts)
        print(f"  {M:5d} rows: {m / reps * 1e6:8.1f} us a call, {m / reps / M * 1e6:7.2f} us a row, "
              f"{reps * M * N * K / m / 1e12:5.2f}e12 multiply-adds/s", flush=True)

# The same with the GPU kept busy: B independent row sets in one call ([B, M, K] input), 4096 rows in all, so the
# rate is throughput and not the latency of one small dispatch.
print("\nbatched: [B, M, K] input, B x M = 4096 rows in one call")
for N, K in ((1024, 2048), (2048, 512)):
    w = mx.random.normal((N, K)) * 0.02
    wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
    sc, bi = sc.astype(mx.bfloat16), bi.astype(mx.bfloat16)
    mx.eval(wq, sc, bi)
    print(f"{N} x {K}, 4-bit g64")
    for M in (1, 2, 3, 4, 6, 8, 12, 16, 17, 32, 64, 256, 4096):
        B = max(1, 4096 // M)
        x = mx.random.normal((B, M, K)).astype(mx.bfloat16)
        mx.eval(x)
        f = lambda: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=4)  # noqa: E731
        mx.eval(f())
        ts = []
        for _ in range(9):
            t = time.perf_counter()
            mx.eval(f())
            ts.append(time.perf_counter() - t)
        m = statistics.median(ts)
        print(f"  {B:5d} x {M:4d} rows: {m * 1e3:7.2f} ms, {m / B / M * 1e6:6.2f} us a row, "
              f"{B * M * N * K / m / 1e12:5.2f}e12 multiply-adds/s", flush=True)
