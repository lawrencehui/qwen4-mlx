"""Latency of one kernel inside a dependency chain (each link reads the previous link's output), vs the same
kernels with no dependencies between them. Per-link time = slope between a chain of N and of 2N links."""
import statistics, sys, time
import mlx.core as mx

def med(fn, n=9, warm=3):
    ts = []
    for i in range(n + warm):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts[warm:])

def per_link(build, N=200):
    a = med(lambda: mx.eval(build(N)))
    b = med(lambda: mx.eval(build(2 * N)))
    return (b - a) / N * 1e6, a * 1e3

TRIV = r"""
  const uint t = thread_position_in_grid.x;
  if (t % STRIDE == 0) out[t / STRIDE] = x[t / STRIDE] + 1.0f;
"""
def triv(threads, tg):
    k = mx.fast.metal_kernel(name=f"triv_{threads}", input_names=["x"], output_names=["out"], source=TRIV,
                             header=f"constant constexpr int STRIDE = {threads // 2048};\n")
    def build(N):
        x = mx.zeros((2048,), dtype=mx.float32)
        for _ in range(N):
            (x,) = k(inputs=[x], grid=(threads, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(2048,)], output_dtypes=[mx.float32])
        return x
    return build

x0 = mx.random.normal((1, 1, 2048)).astype(mx.bfloat16); mx.eval(x0)
for threads, tg in ((2048, 32), (2048, 256), (65536, 32), (262144, 32), (1048576, 32)):
    us, tot = per_link(triv(threads, tg))
    print(f"trivial kernel, {threads:8d} threads, threadgroup {tg:4d}: {us:6.2f} us per chained link", flush=True)

def addchain(N):
    x = x0
    for _ in range(N):
        x = x + 1
    return x
print(f"mlx add (2048 bf16): {per_link(addchain)[0]:6.2f} us per chained link", flush=True)

def mk(O, I, bits, gs, n):
    ws = []
    for i in range(n):
        W = (mx.random.normal((O, I)) * 0.02).astype(mx.bfloat16)
        q = mx.quantize(W, group_size=gs, bits=bits); mx.eval(q); ws.append(q)
    return ws

for O, I, bits, gs, label in ((2048, 2048, 8, 64, "attn-size 8-bit"), (12352, 2048, 8, 64, "GDN in_proj 8-bit"),
                              (2048, 4096, 8, 64, "GDN out_proj 8-bit"), (1024, 2048, 8, 128, "shared gate|up 8-bit"),
                              (260, 8192, 8, 64, "mixer down 8-bit"), (8192, 256, 8, 64, "mixer up 8-bit")):
    ws = mk(O, I, bits, gs, 24)
    mb = (O * I * bits / 8 + 2 * O * (I // gs) * 2) / 1e6
    xin = (mx.random.normal((1, 1, I)) * 0.5).astype(mx.bfloat16); mx.eval(xin)
    def chain(N):
        x = xin
        for i in range(N):
            w, s, b = ws[i % len(ws)]
            y = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=gs, bits=bits)
            # next input: tile/slice the output to the input size (views or one small kernel)
            x = y[..., :I] if O >= I else mx.concatenate([y] * (-(-I // O)), axis=-1)[..., :I]
        return x
    def indep(N):
        return [mx.quantized_matmul(xin, *ws[i % len(ws)], transpose=True, group_size=gs, bits=bits) for i in range(N)]
    c, _ = per_link(chain, 120)
    d, _ = per_link(indep, 120)
    print(f"{label:22s} O={O:6d} I={I:5d} {mb:6.2f} MB: chained {c:6.1f} us/link, independent {d:6.1f} us/kernel, "
          f"read floor at 335 GB/s {mb / 335 * 1e3:5.1f} us", flush=True)
