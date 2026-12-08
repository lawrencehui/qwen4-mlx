"""qwen4-mlx command line.

  qwen4-mlx info                      this machine, versions, whether the model is downloaded
  qwen4-mlx generate "prompt"         one answer, streamed, with tok/s (--mtp: speculative decode, greedy)
  qwen4-mlx serve                     OpenAI-compatible server on 127.0.0.1:8080 (mlx_lm.server with the kernels)
  qwen4-mlx bench                     stock mlx-lm vs the exact and fast profiles (and MTP) on this machine
"""
import argparse, json, os, platform, random, statistics, subprocess, sys, time
from pathlib import Path

from . import DEFAULT_MODEL, __version__, chat_template, data_path, patch, resolve


def sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def machine():
    import mlx.core as mx
    import mlx_lm
    info = mx.device_info()
    return {"chip": sysctl("machdep.cpu.brand_string"), "model": sysctl("hw.model"),
            "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2**30), "macos": platform.mac_ver()[0],
            "gpu": info.get("architecture") or info.get("device_name"),
            "max_working_set_gb": round(info.get("max_recommended_working_set_size", 0) / 2**30, 1),
            "python": platform.python_version(), "mlx": mx.__version__, "mlx_lm": mlx_lm.__version__,
            "qwen4_mlx": __version__}


def cmd_info(a):
    m = machine()
    for k, v in m.items():
        print(f"{k:18s} {v}")
    if m["memory_gb"] and m["memory_gb"] < 48:
        print("\nwarning: the model needs about 30 GB for its weights and 36 to 40 GB at long prompts; "
              "this Mac has less than 48 GB.")
    try:
        from huggingface_hub import try_to_load_from_cache
        from . import DEFAULT_REVISION
        hit = try_to_load_from_cache(a.model, "config.json",
                                     revision=DEFAULT_REVISION if a.model == DEFAULT_MODEL else None)
        print(f"\n{a.model}: {'downloaded' if isinstance(hit, str) else 'not downloaded (about 28 GB on first use)'}")
    except Exception as e:  # noqa: BLE001
        print(f"\ncould not check the Hugging Face cache: {e}")


def has_template(model_dir):
    import pathlib
    d = pathlib.Path(model_dir)
    if (d / "chat_template.jinja").exists():
        return True
    cfg = d / "tokenizer_config.json"
    return cfg.exists() and bool(json.loads(cfg.read_text()).get("chat_template"))


def chat_tokenizer(model_dir):
    from mlx_lm.utils import load_tokenizer
    return load_tokenizer(model_dir, {} if has_template(model_dir) else {"chat_template": chat_template()})


def cmd_generate(a):
    import mlx.core as mx
    import qwen4_tok
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    d = resolve(a.model)
    model, tok = qwen4_tok.load(d)
    patch(model, a.profile)
    if a.raw:
        ids = tok.encode(a.prompt)
    else:
        kw = {} if a.think else {"enable_thinking": False}
        ids = chat_tokenizer(d).apply_chat_template([{"role": "user", "content": a.prompt}],
                                                    add_generation_prompt=True, **kw)
        ids = list(ids["input_ids"] if isinstance(ids, dict) else ids)
    if a.mtp:
        import qwen4_mtp as M
        head = M.load_drafter(d, model).bind(model)
        gen = M.generate_pipelined(model, head, ids, a.max_tokens, block=a.block)
    else:
        import qwen4_kernels as K
        K.FLAGS["V"] = False
        gen = (int(t) for t, _ in generate_step(mx.array(ids), model, max_tokens=a.max_tokens,
                                                 sampler=make_sampler(a.temp, top_p=a.top_p)))
    t0 = time.perf_counter()
    first, out, shown = None, [], ""
    for t in gen:
        if first is None:
            first = time.perf_counter()
        if t in tok.eos_ids:
            break
        out.append(t)
        text = tok.decode(out)
        if not text.endswith("\ufffd"):  # wait for the rest of a split multi-byte character
            sys.stdout.write(text[len(shown):])
            sys.stdout.flush()
            shown = text
    t1 = time.perf_counter()
    n = len(out)
    # The first call of a process also compiles the kernels, so its prefill rate is not a speed: see `bench`.
    print(f"\n\n[{len(ids)} prompt tokens, first token after {first - t0:.1f} s; "
          f"{n} tokens, decode {(n - 1) / max(t1 - first, 1e-9):.1f} tok/s; profile {a.profile}"
          f"{', MTP block %d' % a.block if a.mtp else ''}]", file=sys.stderr)


def kv_bytes_per_token(model_dir):
    """KV-cache bytes one token adds: only the full-attention layers grow with the context."""
    c = json.loads((Path(model_dir) / "config.json").read_text())
    c = c.get("text_config", c)
    n_full = c["layer_types"].count("full_attention") if "layer_types" in c else c["num_hidden_layers"]
    return n_full * 2 * c["num_key_value_heads"] * c["head_dim"] * 2  # K and V, bf16


def _is_oom(e):
    s = str(e)
    return "Insufficient Memory" in s or "OutOfMemory" in s


def _guard_memory(S, caches, kv_per_token):
    """Keep a request from running the GPU out of memory, and recover when one does anyway.

    mlx_lm.server checks nothing before a prefill: an agent session that had filled the prompt cache ran the GPU
    out of memory, the stream was cut with no finish_reason, and the full cache stayed, so every retry failed too.
    Before each request this evicts saved caches (oldest first) until the request fits under 90% of the
    recommended working set, the margin oMLX keeps for Metal's own overhead; after an out-of-memory error it
    clears the cache so the client's retry can succeed; and an error after the stream has started goes to the
    client as an error event instead of a silently closed stream.
    """
    import logging
    import mlx.core as mx

    budget = 0.9 * mx.device_info()["max_recommended_working_set_size"]
    if os.environ.get("QWEN4_MLX_BUDGET_GB"):  # for testing the guard
        budget = float(os.environ["QWEN4_MLX_BUDGET_GB"]) * 1e9
    orig_stream_generate = S.stream_generate

    def evict(need):
        n = 0
        for c in caches:
            while len(c) and mx.get_active_memory() + need > budget:
                c.trim_to(n_sequences=len(c) - 1)
                mx.clear_cache()
                n += 1
        return n

    def stream_generate(*args, prompt, prompt_cache, max_tokens, prefill_step_size=2048, **kw):
        # The new tokens' KV, a reply of up to 8k tokens, and the prefill's working memory, which grows with the
        # whole context (saved prefix included). Measured on the oQ4e-mtp snapshot, fast profile, 2048-token
        # steps: peak above the start was 3.4 GB at a 31.6k prompt and 5.7 GB at 94.8k, KV included, i.e.
        # working memory 2.75 and 3.8 GB, about 2.2 GB + 16.6 KB a token. The constants round both up.
        # On a cache hit prompt_cache is a fresh copy of the saved entry, not yet counted in active memory
        # (measured: an 80-token turn on a ~90k session peaked 2.8 GB above the start); count it whole.
        cached = max((getattr(c, "offset", 0) for c in prompt_cache), default=0)
        need = (sum(c.nbytes for c in prompt_cache) + kv_per_token * (len(prompt) + min(max_tokens, 8192))
                + PREFILL_FIXED + PREFILL_PER_TOKEN * (cached + len(prompt)))
        evicted = evict(need)
        active = mx.get_active_memory()
        mx.reset_peak_memory()
        logging.info(f"qwen4-mlx: {len(prompt)} new prompt tokens; evicted {evicted} saved caches; "
                     f"active {active / 1e9:.1f} GB + need {need / 1e9:.1f} GB, budget {budget / 1e9:.1f} GB")
        if active + need > budget:
            raise MemoryError(f"request needs {need / 1e9:.1f} GB but only {(budget - active) / 1e9:.1f} GB is "
                              f"free with no saved caches left: the prompt is too long for this machine")
        try:
            yield from orig_stream_generate(*args, prompt=prompt, prompt_cache=prompt_cache, max_tokens=max_tokens,
                                            prefill_step_size=prefill_step_size, **kw)
        except Exception as e:
            if not _is_oom(e):
                raise
            for c in caches:
                c.trim_to(n_sequences=0)
            mx.clear_cache()
            raise MemoryError("GPU out of memory; the saved prompt caches were cleared, so a retry should fit") from e
        finally:
            logging.info(f"qwen4-mlx: peak {mx.get_peak_memory() / 1e9:.1f} GB "
                         f"({(mx.get_peak_memory() - active) / 1e9:.1f} GB above the start)")

    S.stream_generate = stream_generate

    orig_headers = S.APIHandler._set_stream_headers
    orig_completion = S.APIHandler.handle_completion

    def _set_stream_headers(self, *args, **kw):
        self._qwen4_streaming = True
        return orig_headers(self, *args, **kw)

    def handle_completion(self, *args, **kw):
        self._qwen4_streaming = False
        try:
            return orig_completion(self, *args, **kw)
        except Exception as e:
            if not self._qwen4_streaming:
                raise
            # OpenAI's stream format: a data event with an "error" object. Clients raise it as an API error with
            # this message (and retry), rather than reporting "stream ended without finish_reason".
            logging.error(f"qwen4-mlx: request failed mid-stream: {e}")
            err = {"error": {"message": str(e), "type": "server_error",
                             "code": "out_of_memory" if isinstance(e, MemoryError) else None}}
            try:
                self.wfile.write(f"data: {json.dumps(err)}\n\n".encode())
                self.wfile.flush()
            except OSError:
                pass

    S.APIHandler._set_stream_headers = _set_stream_headers
    S.APIHandler.handle_completion = handle_completion


PREFILL_FIXED, PREFILL_PER_TOKEN = 2.5e9, 18e3

# OpenAI-style effort names onto the four the Qwen4 template accepts (xhigh, high, low, off).
EFFORTS = {"none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high",
           "xhigh": "xhigh", "max": "xhigh"}


def _pass_reasoning_effort(S):
    """Hand a request's top-level reasoning_effort to the chat template.

    Clients such as pi send their thinking level as OpenAI's top-level reasoning_effort; mlx_lm.server passes only
    chat_template_kwargs to the template, which then thinks at its default, high. pi set to "minimal" thought at
    high on every turn: 6k to 39k characters of thinking on some turns. Explicit chat_template_kwargs still win.
    """
    import logging

    dump = os.environ.get("QWEN4_MLX_DUMP_DIR")  # save each request body, to replay a failure exactly

    def _set(self, body):
        if dump and isinstance(body, dict):
            Path(dump).mkdir(parents=True, exist_ok=True)
            (Path(dump) / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**9}.json").write_text(json.dumps(body))
        if isinstance(body, dict) and isinstance(body.get("reasoning_effort"), str):
            kw = body.get("chat_template_kwargs") or {}
            effort = EFFORTS.get(body["reasoning_effort"].lower())
            if effort and "reasoning_effort" not in kw and "enable_thinking" not in kw:
                body["chat_template_kwargs"] = {**kw, "reasoning_effort": effort}
                logging.info(f"qwen4-mlx: reasoning_effort {body['reasoning_effort']} -> {effort}")
        self.__dict__["_qwen4_body"] = body

    S.APIHandler.body = property(lambda self: self.__dict__.get("_qwen4_body"), _set)


def cmd_serve(a):
    import mlx_lm.server as S
    if a.host not in ("127.0.0.1", "localhost", "::1") and not a.i_know_this_is_exposed:
        sys.exit(f"refusing to bind {a.host}: the server has no authentication. "
                 "Pass --i-know-this-is-exposed if you mean it.")
    orig = S.ModelProvider._load
    profile = a.profile

    def _load(self, *args, **kw):
        orig(self, *args, **kw)
        done = patch(self.model, profile)
        # The kernels were written and checked for one sequence at a time; concurrent requests are queued.
        self.is_batchable = False
        print(f"qwen4-mlx: kernels applied ({profile} profile): {done}", file=sys.stderr, flush=True)

    S.ModelProvider._load = _load
    model = str(resolve(a.model))
    sys.argv = ["mlx_lm.server", "--model", model, "--host", a.host, "--port", str(a.port), *a.extra]
    if "--max-tokens" not in a.extra:
        # mlx_lm.server caps a request that sends no max_tokens at 512, and agent clients such as pi send none:
        # every longer reply then stops at 512 with its tool call cut off and dropped. 262144 is the context
        # window, so, as with Ollama's default, a reply runs until the model ends it.
        sys.argv += ["--max-tokens", "262144"]
    # mlx_lm.server ignores generation_config.json and samples greedily (temperature 0) when a request sends no
    # temperature, as pi does. Greedy decoding on a ~100k-token agent session looped for 34 minutes on "I'm
    # invoking the bash tool" without ever emitting the call. Default to the model's own sampling instead:
    # temperature 1.0, top_p 0.95, top_k 20 (generation_config.json; Qwen's thinking-mode recommendation).
    # A request that sends its own values still wins.
    gen = Path(model) / "generation_config.json"
    gen = json.loads(gen.read_text()) if gen.exists() else {}
    for flag, key in (("--temp", "temperature"), ("--top-p", "top_p"), ("--top-k", "top_k")):
        if flag not in a.extra and key in gen:
            sys.argv += [flag, str(gen[key])]
    if "--prompt-cache-bytes" not in a.extra:
        # Each agent turn saves its whole conversation as a new cache entry (about 1.9 GB at 90k tokens, 20 KB a
        # token), and mlx_lm.server keeps 10 with no byte limit. Ten of them beside the 33 GB of weights ran the
        # GPU out of memory mid-reply, which clients see as a stream cut off with no finish_reason.
        sys.argv += ["--prompt-cache-bytes", "8GB"]
    # mlx_lm.server enforces --prompt-cache-bytes only when it batches requests, and the kernels turn batching
    # off, so the limit goes to the cache itself, which evicts on every insert.
    base_cache = S.LRUPromptCache
    caches = []

    class _ByteCappedCache(base_cache):
        def __init__(self, max_size=10, max_bytes=1 << 63):
            super().__init__(max_size, S.ModelProvider.cap_bytes)
            caches.append(self)

    S.LRUPromptCache = _ByteCappedCache
    orig_init = S.ModelProvider.__init__

    def _init(self, cli_args, *args, **kw):
        orig_init(self, cli_args, *args, **kw)
        S.ModelProvider.cap_bytes = cli_args.prompt_cache_bytes

    S.ModelProvider.__init__ = _init
    _guard_memory(S, caches, kv_bytes_per_token(model))
    _pass_reasoning_effort(S)
    if "--chat-template" not in a.extra and not has_template(model):
        # Given at load, not set afterwards: mlx-lm decides has_chat_template and the tool-call parser from the
        # template when it builds the tokenizer.
        sys.argv += ["--chat-template", chat_template()]
    print(f"qwen4-mlx {__version__}: serving {a.model} at http://{a.host}:{a.port}/v1 ({profile} profile)",
          file=sys.stderr, flush=True)
    S.main()


# ---------------------------------------------------------------- bench

def _timed(gen, n_prompt):
    import mlx.core as mx
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    first, toks = None, []
    for t in gen:
        if first is None:
            first = time.perf_counter()
        toks.append(int(t[0]) if isinstance(t, tuple) else int(t))
    t1 = time.perf_counter()
    return {"prefill_tps": n_prompt / (first - t0), "decode_tps": (len(toks) - 1) / (t1 - first),
            "ttft_s": first - t0, "total_s": t1 - t0, "peak_mem_gb": mx.get_peak_memory() / 1e9, "tokens": toks}


def cmd_bench(a):
    import mlx.core as mx
    import qwen4_kernels as K
    import qwen4_tok
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    info = machine()
    print(json.dumps(info), flush=True)
    d = resolve(a.model)
    model, tok = qwen4_tok.load(d)
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])

    random.seed(20261207)
    cases = []  # (name, ids, gen)
    text = data_path("prompt_public.txt").read_text()
    for n in a.ctx:
        for i in range(a.runs + 1):
            ids = tok.encode(f"[run {random.randrange(10**9)}] " + text)
            while len(ids) < n:
                ids = ids + ids
            cases.append((str(n), ids[:n], a.gen, i == 0))
    if a.long:
        text = data_path("swebench_pytest-9359_32k.txt").read_text()
        for i in range(a.long_runs + 1):
            cases.append(("swebench_32k", tok.encode(f"[run {random.randrange(10**9)}] " + text), 512, i == 0))

    def ar(ids, gen):
        K.FLAGS["V"] = False
        return _timed(generate_step(mx.array(ids), model, max_tokens=gen, sampler=make_sampler(0.0)), len(ids))

    rows = []  # one per (arm, case)

    def record(arm, case, r):
        name, ids, gen, warm = case
        r.update(arm=arm, case=name, prompt_tokens=len(ids), gen=gen, warmup=warm, load=os.getloadavg()[0])
        rows.append(r)
        print(f"  {arm:10s} {name:13s} {'(warm-up) ' if warm else ''}prefill {r['prefill_tps']:6.0f}  "
              f"decode {r['decode_tps']:5.1f}  ({r['total_s']:.1f} s)", flush=True)

    print(f"stock mlx-lm (1-minute load {os.getloadavg()[0]:.1f})", flush=True)
    stock = {}
    for c in cases:
        r = ar(c[1], c[2])
        stock[id(c)] = r["tokens"]
        record("stock", c, r)

    done = patch(model, "fast")
    print(f"kernels: {done}", flush=True)
    head = None
    if not a.no_mtp:
        try:
            import qwen4_mtp as M
            head = M.load_drafter(d, model).bind(model)
        except AssertionError:
            print("no MTP head in this checkpoint: the MTP arm is skipped", flush=True)
    print(f"exact / fast{' / fast+mtp' if head else ''}, alternating (1-minute load {os.getloadavg()[0]:.1f})",
          flush=True)
    for i, c in enumerate(cases):
        for prof in (("exact", "fast") if i % 2 else ("fast", "exact")):
            K.set_profile(prof)
            r = ar(c[1], c[2])
            r["same_as_stock"] = r["tokens"] == stock[id(c)]
            record(prof, c, r)
        if head:
            K.set_profile("fast")
            stats = []
            r = _timed(M.generate_pipelined(model, head, c[1], c[2], block=2, stats=stats), len(c[1]))
            r["accept_rate"] = sum(x for _, x in stats) / max(1, sum(dd for dd, _ in stats))
            record("fast+mtp", c, r)

    summary = {}
    for case in dict.fromkeys(r["case"] for r in rows):
        for arm in ("stock", "exact", "fast", "fast+mtp"):
            rs = [r for r in rows if r["case"] == case and r["arm"] == arm and not r["warmup"]]
            if not rs:
                continue
            s = {k: statistics.median(r[k] for r in rs) for k in ("prefill_tps", "decode_tps", "total_s", "peak_mem_gb")}
            s["runs"] = len(rs)
            if arm == "exact":
                s["identical_to_stock"] = sum(r["same_as_stock"] for r in rs)
            if arm == "fast+mtp":
                s["accept_rate"] = sum(r["accept_rate"] for r in rs) / len(rs)
            summary.setdefault(case, {})[arm] = s

    print(f"\n{info['chip']}, {info['memory_gb']} GB, mlx {info['mlx']}; median of warm runs, greedy")
    print(f"{'prompt':13s} {'engine':10s} {'prefill tok/s':>14s} {'decode tok/s':>13s} {'request s':>10s}  vs stock")
    for case, arms in summary.items():
        base = arms["stock"]
        for arm, s in arms.items():
            note = "" if arm == "stock" else f"x{s['prefill_tps'] / base['prefill_tps']:.2f} / x{s['decode_tps'] / base['decode_tps']:.2f}"
            if arm == "exact":
                note += f"  identical tokens {s['identical_to_stock']}/{s['runs']}"
            if arm == "fast+mtp":
                note += f"  accept {s['accept_rate']:.0%}"
            print(f"{case:13s} {arm:10s} {s['prefill_tps']:14.0f} {s['decode_tps']:13.1f} {s['total_s']:10.1f}  {note}")

    out = a.out or f"qwen4-mlx-bench-{info['chip'].replace(' ', '-')}-{time.strftime('%Y%m%d-%H%M')}.json"
    for r in rows:
        r.pop("tokens", None)
    with open(out, "w") as f:
        json.dump({"machine": info, "model": a.model, "stages": done, "args": vars(a) | {"func": None},
                   "summary": summary, "runs": rows}, f, indent=2)
    print(f"\nwrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qwen4-mlx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def with_model(p, profile=True):
        p.add_argument("--model", default=DEFAULT_MODEL, help=f"Hugging Face repo id or local directory (default {DEFAULT_MODEL})")
        if profile:
            p.add_argument("--profile", choices=["fast", "exact"], default="fast",
                           help="fast (default) or exact: output bit for bit stock mlx-lm's, a little slower")
        return p

    p = with_model(sub.add_parser("info", help="this machine, versions, model download state"), profile=False)
    p.set_defaults(func=cmd_info)

    p = with_model(sub.add_parser("generate", help="answer one prompt, streamed"))
    p.add_argument("prompt")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--think", action="store_true", help="let the model reason first (off by default)")
    p.add_argument("--raw", action="store_true", help="no chat template: continue the prompt text")
    p.add_argument("--mtp", action="store_true", help="speculative decode with the checkpoint's MTP head (greedy)")
    p.add_argument("--block", type=int, default=2, help="MTP verify width (default 2)")
    p.set_defaults(func=cmd_generate)

    p = with_model(sub.add_parser("serve", help="OpenAI-compatible server (mlx_lm.server with the kernels)"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--i-know-this-is-exposed", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("extra", nargs=argparse.REMAINDER, help="after --, passed to mlx_lm.server as is")
    p.set_defaults(func=cmd_serve)

    p = with_model(sub.add_parser("bench", help="stock mlx-lm vs exact vs fast (and MTP) on this machine"), profile=False)
    p.add_argument("--ctx", type=int, nargs="+", default=[512, 4096])
    p.add_argument("--gen", type=int, default=128)
    p.add_argument("--runs", type=int, default=3, help="per prompt length, after one dropped warm-up")
    p.add_argument("--long", action="store_true", help="also a 31.6k-token SWE-bench Lite prompt, 512 tokens out")
    p.add_argument("--long-runs", type=int, default=2)
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_bench)

    a = ap.parse_args(argv)
    if getattr(a, "extra", None) and a.extra[0] == "--":
        a.extra = a.extra[1:]
    a.func(a)


if __name__ == "__main__":
    main()
