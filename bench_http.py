"""One client for every rival engine's HTTP server, so all of them are timed the same way.

python bench_http.py --kind openai|ollama --url URL [--model NAME] --label LABEL [--ctx 512 4096] [--gen 128] [--runs 5]

Prompts: prompt_public.txt with a fresh "[run N]" nonce in front (so no prefix cache can hit), cut to --ctx tokens
with the Qwen4 tokenizer and decoded back to text. Every engine re-tokenizes that text itself; the prompt token
count each engine reports is recorded beside the result. Greedy (temperature 0), --gen tokens, streamed.

Timed at the client: prefill = engine prompt tokens / time to first streamed text, decode = (completion tokens - 1)
/ (last chunk - first chunk), with completion tokens as the engine reports them. The engine's own figures (llama.cpp
timings, Ollama durations, Sinter timings) are stored too. One warm-up run per length is dropped.
  --kind openai   POST URL/v1/completions (llama-server, sinter); sends ignore_eos and cache_prompt=false too
  --kind ollama   POST URL/api/generate with raw=true
Writes results/<LABEL>.json.
"""
import argparse, json, os, pathlib, random, statistics, sys, time, urllib.request

HERE = pathlib.Path(__file__).resolve().parent


def tokenizer():
    from transformers import AutoTokenizer
    snap = next((pathlib.Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots").iterdir())
    return AutoTokenizer.from_pretrained(str(snap))


def stream(req):
    with urllib.request.urlopen(req, timeout=1800) as r:
        buf = b""
        for raw in r:
            buf += raw
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if line.startswith(b"data:"):
                    line = line[5:].strip()
                if not line or line == b"[DONE]":
                    continue
                if not line.startswith((b"{", b"[")):  # SSE comments / keep-alives sent during long prefills
                    print(f"    (skipped stream line: {line[:80]!r})", file=sys.stderr, flush=True)
                    continue
                yield time.perf_counter(), json.loads(line)


def run_openai(url, model, prompt, gen):
    body = {"prompt": prompt, "max_tokens": gen, "temperature": 0, "stream": True, "ignore_eos": True,
            "cache_prompt": False, "stream_options": {"include_usage": True}}
    if model:
        body["model"] = model
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    usage, timings, text = {}, {}, []
    for t, ev in stream(req):
        for c in ev.get("choices", []):
            if c.get("text"):
                first = first or t
                last = t
                text.append(c["text"])
        usage = ev.get("usage") or usage
        timings = ev.get("timings") or timings
    n = usage.get("completion_tokens") or timings.get("predicted_n")
    p = usage.get("prompt_tokens") or timings.get("prompt_n")
    return t0, first, last, n, p, timings, "".join(text)


def run_ollama(url, model, prompt, gen, num_ctx=8192):
    body = {"model": model, "prompt": prompt, "raw": True, "stream": True,
            "options": {"temperature": 0, "num_predict": gen, "num_ctx": num_ctx}}
    req = urllib.request.Request(url + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    final, text = {}, []
    for t, ev in stream(req):
        if ev.get("response"):
            first = first or t
            last = t
            text.append(ev["response"])
        if ev.get("done"):
            final = ev
    timings = {k: final.get(k) for k in ("prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration", "load_duration")}
    return t0, first, last, final.get("eval_count"), final.get("prompt_eval_count"), timings, "".join(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["openai", "ollama"], required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[512, 4096])
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--text", default=str(HERE / "prompt_public.txt"))
    ap.add_argument("--num-ctx", type=int, default=8192, help="Ollama context window")
    a = ap.parse_args()
    tok = tokenizer()
    text = pathlib.Path(a.text).read_text()
    random.seed(20261206 + len(text))  # a different nonce series per prompt text, so no prompt can hit another's cache
    fn = run_openai if a.kind == "openai" else (lambda *x: run_ollama(*x, num_ctx=a.num_ctx))
    out = {"kind": a.kind, "url": a.url, "model": a.model, "gen": a.gen, "load_at_start": os.getloadavg()[0], "ctx": {}}
    print(f"{a.label} (1-minute load {os.getloadavg()[0]:.1f})", flush=True)
    for n in a.ctx:
        rows = []
        for i in range(a.runs + 1):
            prompt = f"[run {random.randrange(10**9)}] " + text
            if n:  # --ctx 0: the whole prompt text as is
                prompt = tok.decode(tok.encode(prompt)[:n])
            t0, first, last, ntok, ptok, timings, gen_text = fn(a.url, a.model, prompt, a.gen)
            r = {"prompt_tokens_engine": ptok, "completion_tokens": ntok, "ttft_s": first - t0,
                 "prefill_tps": (ptok or n) / (first - t0), "decode_tps": (ntok - 1) / (last - first),
                 "engine_timings": timings, "head": gen_text[:80]}
            print(f"  ctx {n} run {i}{' (warm-up)' if not i else ''}: prompt {ptok} prefill {r['prefill_tps']:.0f} "
                  f"decode {r['decode_tps']:.1f} ({ntok} tokens)", flush=True)
            if i:
                rows.append(r)
        m = {k: statistics.median(r[k] for r in rows) for k in ("prefill_tps", "decode_tps", "ttft_s")}
        m["runs"] = rows
        out["ctx"][n] = m
        print(f"ctx {n:5d} {a.label}: prefill {m['prefill_tps']:6.0f} tok/s  decode {m['decode_tps']:5.1f} tok/s", flush=True)
    (HERE / "results" / f"{a.label}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
