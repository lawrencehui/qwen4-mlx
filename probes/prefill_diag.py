"""Why did prefill_profile's 2048-token forward take 40 s when generate_step's 2048-token chunk takes 3.4 s?"""
import pathlib, sys, time
import mlx.core as mx
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K, qwen4_mtp as M, qwen4_tok
model, tok = qwen4_tok.load(sys.argv[1])
print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True), flush=True)
K.FLAGS["V"] = False
ids = tok.encode((HERE / "prompt_text.txt").read_text())
while len(ids) < 4096: ids = ids + ids
def mem(): return f"active {mx.get_active_memory()/1e9:.1f} cache {mx.get_cache_memory()/1e9:.1f} peak {mx.get_peak_memory()/1e9:.1f} GB"
def run(label, n, how):
    cache = model.make_cache()
    t = time.perf_counter()
    model(mx.array(ids[:n])[None], cache=cache)
    if how == "state": mx.eval([c.state for c in cache])
    else: mx.eval(M.cache_arrays(cache))
    dt = time.perf_counter() - t
    print(f"{label:28s} n={n:5d} {dt*1e3:8.0f} ms  {n/dt:6.0f} tok/s  {mem()}", flush=True)
for n in (512, 1024, 2048):
    for i in range(3): run("state", n, "state")
for i in range(3): run("cache_arrays", 2048, "arrays")
stream = mx.new_stream(mx.default_device())
with mx.stream(stream):
    for i in range(3): run("state, own stream", 2048, "state")
