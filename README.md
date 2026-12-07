# qwen4-mlx

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Platform: Apple silicon](https://img.shields.io/badge/platform-Apple%20silicon-lightgrey.svg)](#requirements)
[![MLX 0.32](https://img.shields.io/badge/MLX-0.32-orange.svg)](https://github.com/ml-explore/mlx)
[![Model: Qwen4-35B-A3B](https://img.shields.io/badge/model-Qwen4--35B--A3B-purple.svg)](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)
[![Status: experimental](https://img.shields.io/badge/status-experimental-yellow.svg)](#limitations)

**Faster Qwen4-35B-A3B on Apple silicon.** Hand-written Metal kernels applied to mlx-lm's model with one call,
an OpenAI-compatible server, and a profile whose output is bit for bit stock mlx-lm's.

Measured on an M1 Max 64 GB against stock mlx-lm on the same checkpoint:

- **1.4x faster decode and prefill** with the fast profile.
- **1.26x faster decode with identical output** to stock mlx-lm (the exact profile, checked bitwise).
- **55 to 68 tok/s decode** with the checkpoint's own multi-token-prediction (MTP) head, from 512 to 48k-token
  prompts.
- **Fastest per request on long prompts** of every engine tried: a 48k-token SWE-bench prompt takes 66 s,
  against 92 to 114 s for llama.cpp, Ollama, LiteRT-LM and stock mlx-lm.

## Contents

- [Requirements](#requirements)
- [Install](#install)
- [Usage](#usage)
- [Performance](#performance)
- [Two profiles: fast and exact](#two-profiles-fast-and-exact)
- [How it works](#how-it-works)
- [Limitations](#limitations)
- [Development](#development)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Requirements

- A Mac with Apple silicon and **48 GB of memory or more**; 64 GB for prompts past about 16k tokens. The weights
  take about 30 GB and peak use measured 36 to 40 GB.
- Nothing else: the install script brings uv and Python. (With pip instead: Python 3.11+.)
- About 28 GB of disk for the model, downloaded from Hugging Face on first use.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/lawrencehui/qwen4-mlx/main/install.sh | sh
```

The [script](install.sh) checks that this is an Apple silicon Mac, installs [uv](https://docs.astral.sh/uv/) if it
is missing, and installs the `qwen4-mlx` command in its own Python 3.12 environment. No sudo, nothing
system-wide; run it again to upgrade. If you already use uv, the same in one line:

```bash
uv tool install --python 3.12 git+https://github.com/lawrencehui/qwen4-mlx
```

Check the machine and the model download:

```bash
qwen4-mlx info
```

## Usage

### Ask one question

```bash
qwen4-mlx generate "Write a Python function that checks whether a string is a palindrome."
```

| Option | Effect |
|---|---|
| `--profile exact` | output bit for bit stock mlx-lm's (a little slower) |
| `--mtp` | speculative decoding with the model's MTP head (greedy) |
| `--think` | let the model reason before answering |
| `--temp`, `--top-p`, `--max-tokens` | sampling and length |

### Run a server for agents and apps

```bash
qwen4-mlx serve
```

This is mlx-lm's OpenAI-compatible server with the kernels applied, on `http://127.0.0.1:8080/v1`: chat
completions, streaming, tool calls, and the model's reasoning returned separately. Point any OpenAI client or
coding agent at it:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 200}'
```

Requests run one at a time. Anything after `--` goes to `mlx_lm.server` as is, for example
`qwen4-mlx serve --port 9000 -- --max-tokens 4096`. The server binds to localhost only and has no authentication.

### Benchmark your Mac

```bash
qwen4-mlx bench --long
```

Runs stock mlx-lm, the exact and fast profiles, and fast + MTP on 512 and 4096-token prompts (`--long` adds a
31.6k-token SWE-bench Lite prompt), prints a table and writes a JSON file. Close other GPU work first. On a chip
other than the M1 Max, run this before anything else: the exact profile must report identical tokens to stock.

### From Python

```python
import qwen4_mlx
from mlx_lm.generate import generate_step
import mlx.core as mx

model, tok = qwen4_mlx.load(profile="fast")   # or "exact"
for token, _ in generate_step(mx.array(tok.encode("def fib(n):")), model, max_tokens=64):
    ...
```

## Performance

M1 Max 64 GB, macOS 27.2, mlx 0.32.5, measured 2026-12-07. One engine on the GPU at a time, machine idle,
greedy decoding, median of warm runs. Speed only: output quality across engines was not compared, and each engine
runs its own 4-bit build of the model. Full tables, checkpoints and caveats:
[`results/RIVALS_2026-12-07.md`](results/RIVALS_2026-12-07.md).

### Long prompts: a real SWE-bench task

SWE-bench Lite `pytest-dev__pytest-9359` (a pytest issue plus retrieved source files), the whole prompt as
published: 31.6k and 48.5k tokens, 512 tokens generated. "Request" is the time for one cold request.

| Engine | 32k decode / prefill (tok/s) | 32k request | 48k decode / prefill (tok/s) | 48k request |
|---|---|---|---|---|
| **qwen4-mlx fast + MTP** | **64.7** / 835 | **46 s** | **55.1** / 780 | 71 s |
| **qwen4-mlx fast** | 47.3 / **896** | **46 s** | 45.4 / **882** | **66 s** |
| qwen4-mlx exact | 42.4 / 807 | 51 s | 41.0 / 796 | 73 s |
| llama.cpp + MTP | 51.2 / 521 | 71 s | 48.2 / 515 | 105 s |
| Ollama 0.40.21 (MTP on) | 50.3 / 479 | 76 s | 43.9 / 474 | 114 s |
| LiteRT-LM (GPU) | 46.7 / 617 | 62 s | 45.5 / 602 | 92 s |
| llama.cpp | 40.1 / 583 | 67 s | 38.8 / 573 | 98 s |
| stock mlx-lm | 34.4 / 640 | 64 s | 33.3 / 632 | 92 s |

### Short prompts

128 tokens generated after a 512 or 4096-token code prompt.

| Engine | decode 512 | decode 4096 | prefill 512 | prefill 4096 |
|---|---|---|---|---|
| **qwen4-mlx fast + MTP** | **67.6** | **64.1** | **783** | 889 |
| **qwen4-mlx fast** | 55.0 (1.42x) | 50.3 (1.43x) | 769 (1.36x) | **936** (1.42x) |
| qwen4-mlx exact | 48.7 (1.26x) | 44.8 (1.27x) | 651 (1.15x) | 838 (1.27x) |
| llama.cpp + MTP | 52.0 | 57.0 | 623 | 563 |
| LiteRT-LM (GPU) | 50.8 | 48.2 | 453 | 682 |
| llama.cpp | 45.9 | 44.8 | 686 | 633 |
| Ollama 0.40.21 (MTP on) | 45.6 | 47.5 | 531 | 487 |
| stock mlx-lm | 38.7 | 35.2 | 565 | 659 |

Ratios are against stock mlx-lm on the same checkpoint (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`). On the uniform
4-bit checkpoint (`mlx-community/Qwen4-35B-A3B-4bit-text`) the fast profile decodes faster still, 61.2 / 52.5
tok/s, but has no MTP head.

### Where it wins, and where it does not (M1 Max)

- **Wins: long prompts.** Prefill of 880 to 900 tok/s at 32k to 48k against 474 to 640 for the others; at that
  depth prefill decides the wait. Even the exact profile beats every other engine per request.
- **Wins: decode with MTP**, at every prompt length tried.
- **Loses: plain decode against engines that speculate.** Without MTP, llama.cpp + MTP decodes faster at 4096,
  32k and 48k, and Ollama at 32k.
- **Cost: MTP slows prefill by 7 to 12%.** At 48k with a 512-token answer, plain fast (66 s) beats fast + MTP
  (71 s). MTP pays off with longer answers.
- **Caveat: MTP numbers are an upper end.** These prompts are code, where 83 to 91% of drafts are accepted; chat
  and prose accept fewer, for every engine.

### M5 Pro: preliminary short-prompt results

Apple M5 Pro (Mac17,9), 48 GB, macOS 27.2, GPU `applegpu_g17s`, maximum working set 37.4 GB;
Python 3.12.15, mlx 0.32.5, mlx-lm `0.1.dev1007+g7b35ab571`, qwen4-mlx 0.1.0
(commit `1de21efdad5f4ca3e895d4fa81f867dc577f3104`). Measured 2026-12-07 on AC power with
`qwen4-mlx bench`, using `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`: 128 generated tokens,
greedy decoding, median of three measured runs after one discarded warm-up per prompt and engine.
`--long` was omitted because this Mac has less than 64 GB of memory.
[Full benchmark JSON](https://gist.github.com/lawrencehui/9cae40b56a822b63f35b2b07652d5cef).

Pre-run load:

```text
15:50  up 40 days, 22:03, 1 user, load averages: 5.78 4.75 4.12
```

The benchmark's summary, verbatim (`vs stock` lists prefill / decode ratios):

```text
Apple M5 Pro, 48 GB, mlx 0.32.5; median of warm runs, greedy
prompt        engine      prefill tok/s  decode tok/s  request s  vs stock
512           stock                1472          55.9        2.6
512           exact                1651          66.9        2.2  x1.12 / x1.20  identical tokens 3/3
512           fast                 1365          68.8        2.2  x0.93 / x1.23
512           fast+mtp             1446          81.0        1.9  x0.98 / x1.45  accept 70%
4096          stock                1981          51.6        4.5
4096          exact                2087          55.7        4.2  x1.05 / x1.08  identical tokens 3/3
4096          fast                 1639          63.7        4.5  x0.83 / x1.23
4096          fast+mtp             1584          47.5        5.3  x0.80 / x0.92  accept 91%
```

Both exact-profile rows report `identical tokens 3/3`: generated token sequences matched stock in all
measured runs. This is a token-equality check on these prompts, not a full bitwise logits/cache audit on
this chip. The fast profile improved decode but reduced prefill throughput relative to stock. MTP helped
the shorter prompt and hurt the longer one despite high draft acceptance; acceptance alone does not
account for drafting and verification costs. This run does not establish the cause of that slowdown.

Treat the timings as preliminary: background GPU activity was elevated before the run, and the machine
was not verified idle. Stock was measured first; exact and fast then alternated, with MTP after each pair.
Background load and run order may affect the ratios. These results do not establish a controlled M1 Max
versus M5 Pro comparison or long-context performance on the M5 Pro.

The runtime selected a projection fallback and disabled two prefill stages after checking exactness:

```text
qwen4_kernels: stage F is not bitwise the unfused projections (shared gate|up, member 0, 16 rows, float32 input); the fused weights now run member by member for 2 rows or more
qwen4_kernels: prefill stage Q left OFF: not bitwise equal to mx.quantized_matmul: weight 256 x 8192, 8-bit, 2049 rows
qwen4_kernels: prefill stage Z left OFF: not bitwise equal to mx.gather_qmm at 1280 tokens
```

## Two profiles: fast and exact

The speed ratios below are from the M1 Max measurements above.

| | fast (default) | exact |
|---|---|---|
| Decode vs stock mlx-lm | 1.42x | 1.26x |
| Prefill vs stock mlx-lm | 1.36x to 1.42x | 1.15x to 1.27x |
| Output | within stock's own floating-point noise | bit for bit stock mlx-lm's |
| Use it for | everyday use, agents, chat | evals, regression tests, comparing checkpoints |

The fast profile adds three stages that sum in a different order from mlx's kernels. Its output differs from stock
by about as much as stock differs from itself when a prompt is read in two chunks instead of one (mean KL 0.0047
to 0.0058 against that floor of 0.0050). Greedy text from it diverges from stock at some token.

The exact profile is checked by `exact_audit.py`: unpatched mlx-lm against the patched model, comparing the last
logits and all 102 cache states bitwise after prompts of 300 to 2048 tokens, 48 decode steps, and chunk sizes from
2 to 513 tokens. Any differing bit anywhere propagates, so the whole model is the test.

## How it works

The package patches the loaded mlx-lm model in place. Each stage replaces a chain of small mlx ops with one or two
Metal kernels:

| Stage | What it does | Applies to | Exact |
|---|---|---|---|
| F | one quantized matmul per shared input (4 projections into 1, gate and up into 1) | both | yes |
| A | Gated DeltaNet conv, norms, gates, recurrence and gated norm in one kernel | decode | yes |
| B, G | MoE combine, shared-expert gate, hyper-connection inject and mixer tail, one kernel each | decode | yes |
| R | top-8 of 256 experts plus softmax in one kernel | both | yes |
| P | the n-gram hash and its 16 table lookups in two kernels | decode | yes |
| X | the experts' projections as two direct kernels in mlx's sum order | decode | yes |
| M | the whole hyper-connection mixer in two kernels | decode | no |
| E | router logits from one wide kernel | decode | no |
| Q, T, K, H, Z | prompt-processing versions: faster tiles and thread layouts with the same sums | prefill | yes |
| Y | the experts of a prompt as direct block-multiply kernels | prefill | no |
| MTP | the model's MTP head as a drafter, with verify and rollback through the kernels | decode | no |

Measured gains per stage, the profiling behind them, and what was tried and dropped are in the
[lab notebook](docs/NOTES.md).

### Findings that apply to any MLX code

- **mlx's wired limit is worth 12% of prefill.** `mlx_lm.stream_generate` and the server set it; a bare
  `generate_step` loop, which most benchmark scripts call, does not.
- **In Metal shaders, `acc += a * b` compiles to a fused multiply-add; `p = a * b; acc = acc + p;` does not.** A
  kernel that must match separate mlx ops has to keep them in separate statements.
- **mlx picks its quantized-matmul kernel by row count and number of outputs.** Fusing projections changes the
  second, so a fusion that is exact in decode can be inexact in prefill.
- **Dequantize plus float matmul gives `mx.quantized_matmul`'s exact bits for a prompt chunk** wherever neither op
  splits its sum, and is 15 to 33% faster on this model's weight shapes.

## Limitations

- **One model.** The kernels are written for Qwen4-35B-A3B's architecture.
- **Limited hardware coverage.** The full performance comparisons are from an M1 Max; the M5 Pro has a
  preliminary short-prompt run with matching exact-profile tokens. At load, the fused projections and the
  prefill stages check themselves against mlx's own ops on the real weights and switch off if they disagree;
  the decode kernels do not. Run `qwen4-mlx bench` on a new chip before trusting it.
- **One request at a time.** Batched or concurrent decoding is not supported; the server queues requests.
- **Speed, not quality, was compared across engines.** The fast profile's quality evidence is KL divergence and
  top-1 agreement against stock, not a task benchmark.
- **Unreleased mlx-lm.** Qwen4 is not in an mlx-lm release yet. The package installs mlx-lm from the commit of
  the open PR [ml-explore/mlx-lm#2140](https://github.com/ml-explore/mlx-lm/pull/2140) (on mlx-lm main
  `3c5fda5`), the tree every number here was measured on. That PR adds the model only; the kernels are this repo's.

## Development

```bash
git clone https://github.com/lawrencehui/qwen4-mlx && cd qwen4-mlx
uv venv && uv pip install -e .
```

Tests on tiny random models, no download needed:

```bash
for t in test_*_tiny.py; do .venv/bin/python "$t" || break; done
```

| Path | What |
|---|---|
| `qwen4_kernels.py` | the decode stages and `patch(model, ...)` |
| `qwen4_prefill.py`, `gdn_kernel_a.py` | prefill stages and kernel sources |
| `qwen4_mtp.py` | MTP drafter, verify and rollback, pipelined rounds |
| `qwen4_tok.py` | the Qwen4 tokenizer without the checkpoint's remote code |
| `qwen4_mlx/` | the package: `load()`, the command line, prompts and chat template |
| `exact_audit.py`, `check_*_real.py`, `kl_check*.py` | correctness on the real weights |
| `bench*.py`, `run_*.sh` | the benchmarks behind every table; `run_longctx.sh` and `run_rivals.sh` for the comparisons |
| `results/` | every log and JSON behind the numbers |
| `docs/NOTES.md` | the lab notebook |

Any kernel change should pass `exact_audit.py` (exact stages) or `kl_check.py` (fast stages), and be judged by
`ab_decode.py`, an interleaved A/B on real decode.

## Acknowledgements

- [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple's ML
  research team, which this builds on.
- `jundot`'s Qwen4 MoE support for mlx-lm ([PR 2140](https://github.com/ml-explore/mlx-lm/pull/2140)).
- The Qwen team for Qwen4, and `mlx-community` for the MLX checkpoints. The chat template in
  `qwen4_mlx/data/` is from `mlx-community/Qwen4-35B-A3B-4bit-text` (Apache-2.0).
- The long-context prompt is from [SWE-bench](https://www.swebench.com/) Lite.

## License

[MIT](LICENSE)
