"""Kernel-launching primitives per decode step on the tiny Qwen4 (same ops per layer as the real one; 8 layers =
6 linear-attention + 2 attention, 1 PLE layer). python count_tiny.py F=1,R=1,C=1,A=1 (or 'base')."""
import collections, re, sys, tempfile
import mlx.core as mx
import test_port_tiny as T

VIEWS = {"Reshape", "Broadcast", "Slice", "Split", "Squeeze", "ExpandDims", "StopGradient", "Transpose", "AsStrided",
         "Depends", "BroadcastAxes", "Unflatten", "Flatten"}
m = T.make()
if sys.argv[1] != "base":
    import qwen4_kernels as K
    K.patch(m, **{k: bool(int(v)) for k, v in (p.split("=") for p in sys.argv[1].split(","))})
c = m.make_cache()
ids = list(range(10, 50))
mx.eval(m(mx.array([ids]), cache=c))
mx.eval(m(mx.array([[7]]), cache=c))
out = m(mx.array([[8]]), cache=c)
arrs = []
for cc in c:
    st = cc.state; stack = [st]
    while stack:
        s = stack.pop()
        if isinstance(s, mx.array): arrs.append(s)
        elif isinstance(s, (list, tuple)): stack.extend(s)
f = tempfile.mktemp(suffix=".dot")
mx.export_to_dot(f, out, *arrs)
cnt = collections.Counter(re.findall(r'label ="([^"]*)", shape=rectangle', open(f).read()))
k = {a: b for a, b in cnt.items() if a not in VIEWS}
print(sys.argv[1], "kernels/step", sum(k.values()))
print("  ", dict(sorted(k.items(), key=lambda kv: -kv[1])))
