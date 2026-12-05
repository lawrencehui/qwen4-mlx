"""GPU 'Device Utilization %' (IOAccelerator performance statistics) sampled while the ported model decodes."""
import pathlib, re, statistics, subprocess, sys, threading, time
import mlx.core as mx
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler
HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import qwen4_kernels as K, qwen4_tok

def util():
    out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"], capture_output=True, text=True).stdout
    m = re.search(r'"Device Utilization %"=(\d+)', out)
    return int(m.group(1)) if m else -1

model, tok = qwen4_tok.load(sys.argv[1])
print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True, S=True, D=True))
ids = (tok.encode((HERE / "prompt_text.txt").read_text()) * 2)[:512]
idle = [util() for _ in range(5) if not time.sleep(0.4)]
samples, stop = [], False
def sampler():
    while not stop:
        samples.append(util()); time.sleep(0.25)
n, first = 0, None
th = None
for t in generate_step(mx.array(ids), model, max_tokens=700, sampler=make_sampler(0.0)):
    n += 1
    if n == 60:
        first = time.perf_counter(); th = threading.Thread(target=sampler); th.start()
dt = time.perf_counter() - first
stop = True; th.join()
print(f"idle before decode: {idle}")
print(f"decode {(n - 60) / dt:.1f} tok/s; utilization samples n={len(samples)} median {statistics.median(samples)} min {min(samples)} max {max(samples)}")
print(sorted(samples))
