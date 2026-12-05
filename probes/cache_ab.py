"""Does capping mlx's buffer cache change prefill or decode speed at a 4096-token prompt? Interleaved in one process."""
import pathlib, random, statistics, sys, time
import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K, qwen4_tok
model, tok = qwen4_tok.load(sys.argv[1])
ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True), flush=True)
K.FLAGS["V"] = False
default = mx.set_cache_limit(2 << 30)
mx.set_cache_limit(default)
print("default cache limit GB", default / 2**30, flush=True)
text = (HERE / "prompt_text.txt").read_text()
random.seed(99)
limits = [("default", default), ("2GB", 2 << 30), ("8GB", 8 << 30)]
res = {n: [] for n, _ in limits}
for rep in range(5):
    ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
    while len(ids) < ctx: ids = ids + ids
    ids = ids[:ctx]
    order = limits[rep % 3:] + limits[:rep % 3]
    for name, lim in order:
        mx.set_cache_limit(lim)
        mx.clear_cache()
        t0 = time.perf_counter(); first = None; n = 0
        for t in generate_step(mx.array(ids), model, max_tokens=96, sampler=make_sampler(0.0)):
            if first is None: first = time.perf_counter()
            n += 1
        t1 = time.perf_counter()
        r = (first - t0, (n - 1) / (t1 - first), mx.get_cache_memory() / 1e9, mx.get_active_memory() / 1e9)
        if rep: res[name].append(r)
        print(f"rep {rep} {name:8s} ttft {r[0]:6.3f} s  prefill {ctx / r[0]:6.1f} tok/s  decode {r[1]:5.1f} tok/s  cache {r[2]:4.1f} GB active {r[3]:4.1f} GB", flush=True)
for name, _ in limits:
    tt = statistics.median(x[0] for x in res[name]); dd = statistics.median(x[1] for x in res[name])
    print(f"{name:8s} median ttft {tt:.3f} s  prefill {ctx / tt:.1f} tok/s  decode {dd:.1f} tok/s")
