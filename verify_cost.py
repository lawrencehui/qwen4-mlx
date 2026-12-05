"""What does a target forward over S tokens cost, relative to one decode step? (decides what MTP can gain)

python verify_cost.py MODEL_DIR [--patch] [--ctx 512]

Prefill ctx tokens, then time synchronous forwards of S = 1..6 tokens (logits + every cache array evaluated),
restoring the cache after each so the context stays at ctx. Median of 15 after 5 warm-ups per S.
Writes results/verify_cost_<stock|port>.json.
"""
import argparse, json, pathlib, statistics, sys, time

import mlx.core as mx

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_tok  # noqa: E402
from profile_step import flat_state  # noqa: E402


def snapshot(cache):
    return [list(c.cache) if hasattr(c, "cache") else None for c in cache]


def restore(cache, snap, n):
    for c, s in zip(cache, snap):
        if s is None:
            c.trim(n)
        else:
            c.cache = list(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--patch", action="store_true")
    ap.add_argument("--ctx", type=int, default=512)
    a = ap.parse_args()
    model, tok = qwen4_tok.load(a.model)
    if a.patch:
        import qwen4_kernels as K
        print(K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True), flush=True)
        K.FLAGS["V"] = True  # S > 1 forwards use the decode kernels, as in MTP verify
    ids = (tok.encode((HERE / "prompt_text.txt").read_text()) * 4)[: a.ctx + 16]
    cache = model.make_cache()
    mx.eval(model(mx.array([ids[: a.ctx]]), cache=cache), flat_state(cache))
    mx.eval(model(mx.array([[ids[a.ctx]]]), cache=cache), flat_state(cache))
    out = {}
    for S in (1, 2, 3, 4, 6):
        ts = []
        for i in range(20):
            snap = snapshot(cache)
            x = mx.array([ids[a.ctx + 1: a.ctx + 1 + S]])
            t = time.perf_counter()
            mx.eval(model(x, cache=cache), flat_state(cache))
            ts.append(time.perf_counter() - t)
            for c in cache:
                c.__dict__.pop("_v_gdn", None)
                c.__dict__.pop("_v_ple", None)
            restore(cache, snap, S)
        out[S] = statistics.median(ts[5:]) * 1e3
        print(f"S={S}: {out[S]:.1f} ms  ({out[S] / out[1]:.2f}x S=1)", flush=True)
    tag = "port" if a.patch else "stock"
    tag += f"_{a.ctx}"
    (HERE / "results" / f"verify_cost_{tag}.json").write_text(json.dumps({"ctx": a.ctx, "ms": out}, indent=2))


if __name__ == "__main__":
    main()
