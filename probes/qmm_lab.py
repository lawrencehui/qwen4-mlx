"""The dense quantized matmuls of a prompt chunk (bf16 input): every way to run them, timed alternately.

python probes/qmm_lab.py [--tokens 512 2048] [--reps 7] [--bits 8] [--shapes 12352x2048 2048x4096] [--direct ..]

Default shapes: Gated DeltaNet's fused in-proj (12352 x 2048) and out-proj (2048 x 4096). Arms:
  stock            mx.quantized_matmul (qmm_t on 32 x 32 x 32 tiles on every GPU before the M5)
  tile BMxBNxBK    mlx's qmm_t_impl, from the headers the installed mlx ships, on other tiles (lab_kernels.qmm_t)
  direct TMxTN     a dense direct-load kernel (lab_kernels.dmm): 8 TM rows x 8 TN weight rows a simdgroup,
                   packed weights read straight into the 8 x 8 block multiply, no threadgroup tile
  dequant+matmul   mx.dequantize then the float matmul, every call (bf16): stage Q (qwen4_prefill.q_mm). The
                   line says whether q_ok() accepts the call; where it does the result must be bitwise
  cached bf16/f16  the float matmul on weights dequantized once (what a float copy of the weights would cost
                   in time; it costs 2 bytes a weight in memory)
Every arm's output is compared with stock (bitwise or not) and with a float32 reference (float32 weights from
the stored scales, float32 matmul): mean abs error / mean abs.
"""
import argparse, pathlib, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import qwen4_prefill as PF  # noqa: E402
from probes import lab_kernels as LK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="*", default=[512, 2048])
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--shapes", type=str, nargs="*", default=["12352x2048", "2048x4096"])
    ap.add_argument("--direct", type=str, nargs="*", default=[])
    ap.add_argument("--preload", type=int, nargs="*", default=[0])
    a = ap.parse_args()
    mx.set_cache_limit(2 << 30)
    mx.random.seed(0)
    tiles = [(64, 64, 32)]
    bad = 0
    for N, K in (tuple(int(v) for v in s.split("x")) for s in a.shapes):
        w = mx.random.normal((N, K)) * 0.02
        wq, sc, bi = mx.quantize(w, group_size=64, bits=a.bits)
        sc, bi = sc.astype(mx.bfloat16), bi.astype(mx.bfloat16)
        w32 = mx.dequantize(wq, sc.astype(mx.float32), bi.astype(mx.float32), group_size=64, bits=a.bits)
        assert w32.dtype == mx.float32
        wb = mx.dequantize(wq, sc, bi, group_size=64, bits=a.bits)
        wh = w32.astype(mx.float16)
        mx.eval(wq, sc, bi, w32, wb, wh)
        for S in a.tokens:
            x = mx.random.normal((1, S, K)).astype(mx.bfloat16)
            mx.eval(x)
            fns = {"stock": lambda: mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=a.bits)}
            for v in tiles:
                fns[f"tile {v[0]}x{v[1]}x{v[2]}"] = (lambda v=v: LK.qmm_t(x, wq, sc, bi, 64, a.bits, *v))
            for d in a.direct:
                tm, tn = (int(s) for s in d.split("x"))
                for pre in a.preload:
                    fns[f"direct {tm}x{tn}{' preload' if pre else ''}"] = (
                        lambda tm=tm, tn=tn, pre=pre: LK.dmm(x, wq, sc, bi, 64, a.bits, TM=tm, TN=tn, preload=bool(pre)))
            fns["dequant+matmul"] = lambda: PF.q_mm(x, wq, sc, bi, 64, a.bits)
            elig = PF.q_ok(x, wq, sc, bi, 64, a.bits)
            fns["cached bf16"] = lambda: x @ wb.T
            fns["cached f16"] = lambda: (x.astype(mx.float16) @ wh.T).astype(mx.bfloat16)
            ref = (x.astype(mx.float32) @ w32.T)
            stock = fns["stock"]()
            mx.eval(ref, stock)
            den = mx.abs(ref).mean().item()
            info = {}
            for n, f in list(fns.items()):
                try:
                    y = f()
                    mx.eval(y)
                except Exception as e:  # noqa: BLE001
                    print(f"  {n}: failed: {str(e).splitlines()[-1][:300]}", flush=True)
                    del fns[n]
                    continue
                same = bool(mx.array_equal(y.view(mx.uint16), stock.view(mx.uint16)).item())
                err = (mx.abs(y.astype(mx.float32) - ref).mean() / den).item()
                info[n] = ("bitwise" if same else "differs", err)
            ts = {n: [] for n in fns}
            names = list(fns)
            for r in range(a.reps + 1):
                for n in names[r % len(names):] + names[:r % len(names)]:
                    t = time.perf_counter()
                    mx.eval(fns[n]())
                    if r:
                        ts[n].append(time.perf_counter() - t)
            print(f"{N} x {K}, {a.bits}-bit g64, {S} tokens", flush=True)
            base = statistics.median(ts["stock"])
            for n in fns:
                m = statistics.median(ts[n])
                note = ""
                if n == "dequant+matmul":
                    note = "  q_ok" if elig else "  not q_ok"
                    if elig and info[n][0] != "bitwise":
                        bad += 1
                        note += "  ELIGIBLE BUT NOT BITWISE"
                print(f"  {n:22s} {m * 1e3:7.2f} ms  x{base / m:5.3f}  {S * N * K / m / 1e12:5.2f}e12 madd/s  "
                      f"{info[n][0]:8s} err vs f32 {info[n][1]:.2e}{note}", flush=True)
        del w, wq, sc, bi, w32, wb, wh
        mx.clear_cache()
    return bad


if __name__ == "__main__":
    sys.exit(main())
