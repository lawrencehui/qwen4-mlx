"""How fast can a Metal kernel read memory on this GPU? One buffer of NB bytes, each thread sums CH uint32 words
(contiguous per thread, adjacent threads read adjacent chunks), one float out per thread. Median of 15 evals.
Also: the same bytes split into NK independent kernels in one eval (as a decode step's matmuls are)."""
import statistics, sys, time
import mlx.core as mx

SRC = r"""
  const uint t = thread_position_in_grid.x;
  uint acc = 0;
  for (int i = 0; i < CH; ++i) acc += buf[t * CH + i];
  out[t] = (float)(acc & 0xffff);
"""
def kern(CH):
    return mx.fast.metal_kernel(name=f"readc_{CH}", input_names=["buf"], output_names=["out"], source=SRC,
                                header=f"constant constexpr int CH = {CH};\n")
def med(fn, n=15, warm=4):
    ts = []
    for i in range(n + warm):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts[warm:])

NB = 1 << 30
buf = mx.random.randint(0, 1 << 30, (NB // 4,)).astype(mx.uint32)
mx.eval(buf)
print("buffer", NB / 1e6, "MB")
for CH in (4, 16, 64, 256, 1024, 4096):
    k = kern(CH)
    nt = NB // 4 // CH
    for tg in (32, 256, 1024):
        t = med(lambda: mx.eval(k(inputs=[buf], grid=(nt, 1, 1), threadgroup=(tg, 1, 1), output_shapes=[(nt,)], output_dtypes=[mx.float32])[0]))
        print(f"CH={CH:5d} words/thread  threadgroup {tg:5d}  {t*1e3:7.2f} ms  {NB / t / 1e9:6.1f} GB/s", flush=True)
# the same 1 GB as NK independent kernels in one eval
for NK, CH in ((40, 64), (400, 64), (40, 256)):
    parts = [buf[i * (NB // 4 // NK):(i + 1) * (NB // 4 // NK)] for i in range(NK)]
    parts = [mx.contiguous(p) for p in parts]; mx.eval(parts)
    k = kern(CH); nt = NB // 4 // NK // CH
    t = med(lambda: mx.eval([k(inputs=[p], grid=(nt, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(nt,)], output_dtypes=[mx.float32])[0] for p in parts]))
    print(f"{NK} kernels x {NB / NK / 1e6:.1f} MB, CH={CH}: {t*1e3:7.2f} ms  {NB / t / 1e9:6.1f} GB/s", flush=True)
t = med(lambda: mx.eval(mx.sum(buf)))
print(f"mx.sum(uint32 buffer): {t*1e3:.2f} ms  {NB / t / 1e9:.1f} GB/s")
