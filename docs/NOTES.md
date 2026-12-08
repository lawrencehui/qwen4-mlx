# qwen4-mlx lab notebook

The working record behind the [README](../README.md), in the order the work was done. Numbers here are the
numbers of the day they were measured; the README has the current ones. Read the last sections first: earlier
sections call stages R, B and F exact on the strength of tests that later proved too small. Paths are relative to
the repository root.

## Serving memory guards (2026-12-08)

pi on `qwen4-mlx serve` failed with "Stream ended without finish_reason": the GPU ran out of memory mid-reply
(`kIOGPUCommandBufferCallbackErrorOutOfMemory` in the server log). mlx_lm.server had kept 10 saved prompt caches
(19.25 GB at a ~90k-token session, 20 KB a token) beside the 33 GB of weights, never limits their bytes when it
serves one request at a time, and kept the full cache after the error, so every retry failed the same way.
`serve` now (`_guard_memory` in `cli.py`):

- caps saved caches at 8 GB (`--prompt-cache-bytes`, also llama.cpp's `--cache-ram` default), enforced in the cache;
- before each request, evicts saved caches until weights + caches + the request fit under 90% of the recommended
  working set (50.1 GB here; the margin oMLX keeps), and refuses with a clear error if it still does not fit;
- clears the caches after an out-of-memory error, so the client's retry can fit;
- sends a failure after the stream has started as an OpenAI `error` event, which pi's OpenAI SDK raises with
  the message, instead of closing the stream.

The request estimate is the new tokens' KV, an 8k reply, and prefill working memory of 2.5 GB + 18 KB per context
token. Measured peak above the start (fast profile, 2048-token prefill steps): 3.4 GB at a 31,628-token prompt and
5.7 GB at 94,833 (KV included), i.e. working memory 2.75 and 3.8 GB. Checked through the server with a test budget
of 38.3 GB: a second 32k prompt evicted the first's cache and ran; a 95k prompt got the error event; the next
request ran. The out-of-memory path was checked in-process with a simulated Metal error, not a real one. A pi
task (fix a bug, run it) completed against the restarted server. Not measured: prefill above 95k tokens.

Later the same day: the estimate now also counts the copy of a saved cache that a turn works on (an 80-token turn
on a ~90k session peaked 2.8 GB above its start, against a 2.7 GB estimate). And `serve` now defaults to the
model's own sampling from `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20): pi sends no
temperature, mlx_lm.server then decoded greedily, and on a ~100k-token session the model repeated "I'm invoking
the bash tool" for 34 minutes without emitting the call. A request's own values still win.

## oMLX 0.8.6rc1 against us (measured 2026-12-07 22:34 to 23:25)

oMLX 0.8.6rc1, the release wheel (`omlx-0.8.6rc1-cp312`, GitHub release asset; not the app), served on 127.0.0.1 with
`--no-cache` (no SSD prefix cache) on the same oQ4e-mtp snapshot (1818a05, linked into its model folder). Same client
(`bench_http.py`), prompts, nonces, greedy, generated lengths and run counts as the other rivals; one engine on the
GPU. `run_rivals.sh omlx omlx_nomtp omlx_dflash` and `run_longctx.sh omlx omlx_nomtp omlx_dflash` reproduce it.
Arms: `omlx` = its own default for Qwen4 (Lightning MTP on, adaptive depth); `omlx_nomtp` = MTP off; `omlx_dflash`
= DFlash with `RadixArk/Qwen4-35B-A3B-Dflash2` (162f0a5, block 4). Our rows are from `RIVALS_2026-12-07.md`
(measured 2026-12-06/07, another session), not interleaved with these.

Short context (512 / 4096-token prompt, 128 generated, median of 5 after a warm-up):

| engine | decode 512 | decode 4096 | prefill 512 | prefill 4096 | request 512 | request 4096 |
|---|---|---|---|---|---|---|
| oMLX DFlash2 | 57.4 | **85.1** | 572 | 709 | 3.1 s | 7.3 s |
| oMLX Lightning MTP (default) | **71.3** | 77.2 | 549 | 662 | 2.7 s | 7.8 s |
| ours fast + MTP block 2 | 67.6 | 64.1 | **783** | 889 | **2.5 s** | **6.6 s** |
| oMLX, MTP off | 62.5 | 58.2 | 545 | 658 | 3.0 s | 8.4 s |
| ours fast | 55.0 | 50.3 | 769 | **936** | 3.0 s | 6.9 s |

Long context (SWE-bench `pytest-dev__pytest-9359`, 31,598 and 48,456 tokens, 512 generated, median of 3):

| engine | 32k decode / prefill | 32k request | 48k decode / prefill | 48k request |
|---|---|---|---|---|
| ours fast + MTP block 2 | 64.7 / 835 | **46 s** | 55.1 / 780 | 71 s |
| ours fast | 47.3 / **896** | **46 s** | 45.4 / **882** | **66 s** |
| oMLX Lightning MTP (default) | **70.8** / 648 | 56 s | **60.6** / 646 | 84 s |
| oMLX DFlash2 | 67.6 / 681 | 54 s | 50.6 / 672 | 82 s |
| oMLX, MTP off | 52.5 / 681 | 56 s | 52.9 / 672 | 82 s |

"Request" = prompt tokens / prefill + (generated - 1) / decode, from the medians (as in `RIVALS_2026-12-07.md`).

- **oMLX decodes faster than us in every matched arm.** Plain decode, no speculation: 62.5 / 58.2 against our fast
  55.0 / 50.3 (+14%, +16%). With speculation at 4096: DFlash2 85.1 and Lightning MTP 77.2 against our MTP 64.1;
  at 48k 60.6 against 55.1.
- **We prefill 1.3 to 1.4x faster** (769 to 936 against 545 to 709), so we still finish a single request first at
  every prompt length measured: 2.5 against 2.7 s at 512, 6.6 against 7.3 s at 4096, 66 against 82 s at 48k.
  With longer answers oMLX catches up: at a 4096 prompt its DFlash2 overtakes our MTP after about 300 generated
  tokens; at 48k its MTP overtakes our plain fast profile after about 3,600 (arithmetic from the medians above).
- **Why its decode is faster** (its own per-request log, `rival_omlx_server.log`, plus our `verify_cost.py`): a
  Lightning MTP round costs it 20.1 to 22.4 ms of target forward for 1.62 to 1.97 tokens; our 2-token verify is
  24.9 ms and our 1-token step 20.6 ms. Its source has M1-only multi-row verify kernels (`m1_verify_qmv.py`: weights
  unpacked once for all rows; `m1_verify_mma.py` for 5 to 16 rows) and an expert-ordered verify gather
  (`moe_verify_gather.py`), plus an adaptive draft depth. Its plain-decode lead is not explained by these and was
  not profiled.
- Acceptance in its logs: Lightning MTP 55 to 73% at 512 and 82 to 92% at 4096; DFlash2 54 to 66% at 512 and 82 to
  89% at 4096, 64 to 79% at 32k/48k. DFlash2 loses to plain decode at 512 (57.4 against 62.5).
- Spread: one of three long runs per speculative arm decoded much faster (96.8 and 101.7 tok/s at 32k); medians are
  used. Plain arms varied by under 1%.
- Conditions: 1-minute load 2.6 to 2.95 at the start of the short arms (5-minute load up to 4.7) and 1.2 to 2.95 for
  the long ones (`rivals_conditions.log`, `longctx_conditions.log`). Its memory guard was left at its default
  (balanced). Setup beyond the wheel: `trust_remote_code` for the checkpoint's tokenizer code (read first: tiktoken
  and transformers only), and `xgrammar` (which pulled torch), imported by that tokenizer file.
- Not compared: output quality; oMLX's speculative output is not checked against stock tokens (ours: exact profile
  only). Splash 1.7.7 was not run.

## Earlier comparison (measured 2026-12-05)

![Decode speed](decode.svg)

![Prefill speed](prefill.svg)

Greedy, 128 tokens, median of 5 warm runs, every MLX row on the same nonce prompts. The charts and this table
are drawn from the result files by `docs/make_charts.py`.

| | decode 512 | decode 4096 | prefill 512 | prefill 4096 | output |
|---|---|---|---|---|---|
| stock mlx-lm (main + PR 2140) | 39.1 | 35.5 | 566 | 661 | reference |
| LiteRT-LM nightly, Metal, its own 29.4 GB build | 51.0 | 47.8 | 450 | 674 | another model file |
| **port, exact profile** | **48.9** (x1.25) | **45.0** (x1.27) | **649** (x1.15) | **838** (x1.27) | stock's bits |
| **port, fast profile** | **55.6** (x1.42) | **50.2** (x1.41) | **771** (x1.36) | **936** (x1.42) | within stock's own float noise |
| port, fast + pipelined MTP* | **76.1** (block 2) | **60.3** (block 3) | | | not token-identical to plain decode: same 128 tokens in 1 of 5 runs at 512, 2 of 5 at 4096 |

Sources: `results/bench_profiles_z.json` (stock, exact, fast: 2026-12-05 13:40, 1-minute load about 2, wired
limit set as `mlx_lm.stream_generate` sets it; stock measured first because the patch is one-way, the two
profiles then alternating). `results/final3_*.json` and `final3_litert_*.log` (MTP and LiteRT: 2026-12-05 02:12,
1-minute load 2.8 to 7.7, another session's simulator on the GPU).

\* The MTP row and LiteRT come from the earlier run. That run had no wired limit (it costs MLX prefill, not
decode) and predates the fixes to stages R, B and F; plain decode in it was 55.7 / 50.6, the same as the fast
profile today (55.6 / 50.2), so I expect the MTP numbers to hold. Not re-measured.

For scale, the same protocol on the previous generation, Qwen3.6-35B-A3B 4-bit, stock mlx-lm (first session,
no wired limit): 71.8 / 70.4 decode, 665 / 791 prefill. Qwen4 adds hyper-connection mixers around every block and
a 12.8 GB n-gram embedding; stock mlx-lm decodes it at about half of Qwen3.6's speed, and this port takes back
part of that gap.

## Two profiles (2026-12-05 state)

```python
import mlx.core as mx
import qwen4_kernels as K, qwen4_tok
from mlx_lm.generate import generate_step

model, tok = qwen4_tok.load(MODEL_DIR)
K.patch(model, F=True, R=True, C=True, A=True, B=True, G=True, I=True, M=True, P=True, E=True, X=True,
        Y=True, Q=True, H=True, T=True, K=True, Z=True)   # F and the prefill stages self-test on the real weights at load
K.set_profile("exact")                                   # or "fast"; switchable at any time
mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])   # as mlx_lm.stream_generate does
for token, _ in generate_step(mx.array(tok.encode(prompt)), model, max_tokens=256): ...
```

- **exact**: every stage whose output is unpatched mlx-lm's bits. Use it where a result has to be reproducible
  against stock mlx-lm: evals, regression tests, comparing checkpoints.
- **fast**: adds three stages that sum in another order than mlx's kernels (M, E, Y) and fuses projections at
  every row count. Its output differs from stock by about as much as stock differs from itself when a prompt is
  read in two chunks instead of one: stage Y mean KL 0.0047 against that floor of 0.0050 (2048-token prompt,
  256 teacher-forced steps), the decode stages with M, P, E 0.0058 against 0.0050 (top-1 0.969 against 0.984,
  `results/kl_check_MPE.log`). Greedy text from the fast profile diverges from stock at some token.

## What is in it

| stage | what | where | in exact | measured gain |
|---|---|---|---|---|
| F | one quantized matmul per shared input (Gated DeltaNet and attention in-projections 4 into 1, shared expert and experts gate/up 2 into 1), a member run on its own where mlx would pick another kernel | both | yes | F + C +7% decode (ablation) |
| A | Gated DeltaNet conv + norms + gates + recurrence + gated norm in one kernel | decode | yes | +9% decode (ablation) |
| B, G | MoE combine, shared-expert gate and hyper-connection inject; mixer tail; one kernel each a layer | decode | yes | +7% decode (ablation) |
| R | top-8 of 256 + softmax in one kernel, in mlx's arithmetic | both | yes | within noise |
| P | the n-gram hash and 16 table lookups in two kernels | decode | yes | see notebook |
| X | the experts' gate/up + SwiGLU and down projection as two direct kernels in mlx's sum order | decode | yes | +3.8% plain, +6.5% MTP |
| M | the whole hyper-connection mixer in two kernels on the packed 8-bit weights | decode | no | +7.5% decode |
| E | router logits from one wide kernel | decode | no | +4.2% decode |
| Q | dense quantized matmuls of a prompt as dequantize + mlx's float matmul (same bits, bigger tiles) | prefill | yes | +7 to 11% prefill |
| T | the Gated DeltaNet recurrence in another thread layout with the same sums | prefill | yes | 2.6x the stock kernel, +8% prefill at 2048 |
| K | combine and mixer-tail kernels on prompt chunks | prefill | yes | +5% prefill at 2048 |
| H | n-gram kernels on prompt chunks | prefill | yes | about 5 ms a forward |
| Z | the experts of long prompts on mlx's own gather kernel with 32 x 64 tiles | prefill | yes | +5% at 2048, on from 1280 tokens |
| Y | the experts of a prompt as direct block-multiply kernels on the packed 4-bit weights | prefill | no | +13 to 19% prefill |
| MTP | the checkpoint's MTP head as drafter, verify + rollback through the kernels, pipelined rounds | decode | no | 1.37x over plain at 512, 1.19x at 4096 |

Gains are from interleaved A/Bs on the real model; each stage's section in the notebook names its result file.
The gains are not additive and were measured at different points in the work.

## How "exact" is checked

`exact_audit.py` runs unpatched mlx-lm first, then the patched model per set of stages, and compares bitwise:
the last logits and all 102 cache states after prompts of 300, 1400 and 2048 tokens, the logits of 48 decode
steps, and one forward of each of 8 to 21 chunk sizes from 2 to 513 tokens. Any element that differs anywhere
moves what comes after it, so the whole model is the test.

This audit is the reason the exact profile exists. Its first run found three stages I had called exact that were
not: the router's softmax (47% of routing weights one bit off), a multiply-add the Metal compiler had fused (3
outputs per million one bf16 step off; the tiny-model tests of 8192 elements could not see it), and the fused
projections from 3 rows up. All three are fixed. The fused projections and the prefill stages also test themselves against stock on the
real weights at load and switch themselves off, loudly, if they do not match; the decode kernels do not.

## Findings that apply beyond this model

- **mlx's wired limit is worth 12% of prefill.** `mlx_lm.stream_generate` and the server set it; a bare
  `generate_step` loop, which is what most benchmark scripts call, does not. 4096-token prompt: 736 against 822
  tok/s, decode unchanged. Benchmarks that skip it understate MLX prefill.
- **In MSL, `acc += a * b` is contracted to a fused multiply-add; `p = a * b; acc = acc + p;` is not.** A kernel
  that has to match separate mlx ops must keep them in separate statements.
- **mlx picks its quantized-matmul kernel by row count and by number of outputs.** Fusing projections changes
  the second, so a fusion that is exact in decode can be inexact in prefill.
- **A kernel's output rows that it never writes can hold the previous run's correct values.** Test kernels on
  data they have not run on.
- **mlx-lm's Gated DeltaNet kernel loads its keys and queries twice per step.** A layout that loads them once
  and keeps mlx's sum chains is 2.6x faster with the same bits (stage T).
- **Dequantize + float matmul gives `mx.quantized_matmul`'s exact bits for a prompt chunk** wherever neither
  op splits its sum, and is 15 to 33% faster on the model's seven weight shapes on this GPU (stage Q).

## Limits

- One machine (M1 Max 64 GB, `applegpu_g13s`), mlx 0.32.5, mlx-lm at 3c5fda5 + draft PR 2140, batch 1, greedy.
  On another GPU the self-tests decide which stages run; the M5's matrix kernels change mlx's routes.
- One kind of prompt (source code) in every speed and audit number.
- LiteRT-LM runs another weights file and quantization (29.4 against 35.2 GB) through its own benchmark tool;
  output quality of the two builds is not compared. oMLX 0.8.6rc1 was run on 2026-12-07 (section at the top),
  in a later session than our rows; Splash was not run.
- No task-level eval of the fast profile; its quality evidence is KL and top-1 agreement on 256 teacher-forced
  steps and greedy runs on 6 prompts.
- Two open gaps: exact versions of M and E (the 10% decode gap between profiles) and a faster exact expert
  kernel for prompts under 1280 tokens.

## Setup

Python 3.12 on Apple silicon. The current numbers are in the comparison above; the notebook sections below keep
the numbers of the day they were measured.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
git clone https://github.com/ml-explore/mlx-lm vendor/mlx-lm && git -C vendor/mlx-lm checkout 3c5fda5
git -C vendor/mlx-lm apply ../../patches/mlx-lm-3c5fda5-pr2140.diff   # draft PR ml-explore/mlx-lm#2140, applied by hand
.venv/bin/pip install -e vendor/mlx-lm
.venv/bin/python test_port_tiny.py && .venv/bin/python test_mixer_tiny.py     # tiny random models, no download
.venv/bin/python test_router_tiny.py && .venv/bin/python test_mtp_tiny.py
.venv/bin/python test_expert_tiny.py && .venv/bin/python test_shared_tiny.py
.venv/bin/python test_prefill_tiny.py
```

With the 35.2 GB checkpoint (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) in the Hugging Face cache:

```bash
.venv/bin/python bench_mtp.py MODEL_DIR --label try --ctx 512 --blocks 2 3 --loop pipelined --adaptive
./run_final.sh TAG        # every arm of the final table, plus LiteRT-LM if .venv-litert and its model file exist
```

Files: `qwen4_kernels.py` (the port: `patch(model, ...)`), `qwen4_prefill.py` (the two prefill stages),
`ab_prefill.py` (interleaved A/B of them on prompt forwards), `gdn_kernel_a.py` (one kernel's source), `qwen4_mtp.py`
(MTP head, verify + rollback, pipelined loop), `qwen4_tok.py` (tokenizer without remote code), `bench*.py`,
`test_*_tiny.py`, `check_*_real.py` and `kl_check*.py` (correctness on real weights), `ab_decode.py` (interleaved
A/B of run-time flags on real decode, the judge for any kernel change), `knockout_profile.py`, `glue_profile.py`,
`matmul_floor.py`, `matmul_ceiling.py` and `probes/` (where the time goes), `results/` (every log and JSON behind
the numbers below). `prompt_text.txt` and the logs that echo it hold source text from a private repo.

## What the CUDA fork does, and what the MLX port does instead

alesha-pro/Strata `qwen4-opt` (commit 3c7556d, README 2026-12-04, its own numbers on one RTX 3090, not reproduced):
decode 288.8 tok/s prose / 319.6 code with MTP; 181.4 without MTP (165.6 before its changes).

| fork change (CUDA) | MLX port here (`qwen4_kernels.py`) | exact vs stock mlx_lm? |
|---|---|---|
| fused 256x8 router + resident expert planner, one launch | **R**: one Metal kernel, top-8 of 256 + softmax of the 8 picked logits (planner moot: unified memory) | yes (tiny model; real model below) |
| sm_86 kernel fusion: fused quantized GEMVs | **F**: one quantized matmul per shared input (GDN 4->1, attention+indexer 4->1, shared expert 2->1, expert gate/up 2->1) | yes, bitwise |
| fused Gated DeltaNet (`gdn_ab_body`) | **A**: our Qwen3.6 kernel A (conv+silu+norm_qk+g/beta+recurrence+gated norm), with Qwen4's sigmoid gate | yes, bitwise |
| fused bf16 elementwise paths | **B**: MoE combine + shared expert gate + hyper-connection inject, one kernel/layer; **G**: GatedResidual mix + inject weights, one kernel; **C**: mx.compile of remaining chains; **I**: constant gather_qmm row indices | yes, bitwise |
| native MTP, Q4_0 experts, 40.5K draft vocab | `qwen4_mtp.py`: the checkpoint's MTP head as a drafter on the ported target, verify + rollback through the kernels, optional draft vocabulary (see "MTP on the port" below) | within float noise (KL) |
| int8 KV, 256K context in 24 GB | mlx `kv_bits` exists; only 10 of 40 layers hold KV, so it is a memory lever, not a speed one | n/a |

Rounding rule learned on the way: in `mx.fast.metal_kernel`, MSL's native `bfloat` operators round differently from
MLX's bf16 ops (49 of 256 elements differed on the inject step). Doing each op in float and rounding once to bf16
matches MLX bit for bit. `mean` over the 4 hyper streams is a sequential bf16 sum, rounded after every add, then /4.

## Tests

- `test_port_tiny.py`: tiny random quantized bf16 Qwen4 (mlx-lm's test config, 8 layers, 128-dim GDN heads, sigmoid
  gate). Each stage alone and all together vs stock: logits and 24 greedy steps. All stages bitwise equal.
  Mutation checks (corrupted fused scales; silu gate in kernel A; wrong stream in B and G) each move logits by >1.1,
  so a zero diff means the path ran and matched, not that it was skipped. Kernel A's call count is asserted.
- Decode kernels per step on the tiny model: 787 stock -> 418 with every stage (-47%).

## Results (measured 2026-12-04, M1 Max 64 GB, mlx 0.32.5, greedy, 128 tokens, median of warm runs)

Decode / prefill tok/s at a 512 / 4096-token prompt. Same prompt text, nonces and protocol in every row.

| engine | decode 512 | decode 4096 | prefill 512 | prefill 4096 | peak GB |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B 4-bit, stock mlx-lm (control) | 71.8 | 70.4 | 665 | 791 | 21.5 |
| **Qwen4-35B-A3B oQ4e, stock mlx-lm** (main + PR 2140) | **35.2** | **32.7** | 507 | 572 | 36.0 |
| Qwen4, mlx-lm + this port (all stages) | **43.2** (+23%) | **39.5** (+21%) | 523 | 595 | 36.5 |
| Qwen4, mlx-vlm 0.8.3 plain | 30.1 | 27.7 | 420 | 461 | |
| Qwen4, mlx-vlm 0.8.3 native MTP, block 2 / 3 / 4 | 33.8 / **35.0** / 31.1 | 33.1 / 33.8 / 30.4 | ~455 | ~465 | |

Cumulative ablation (`ablate.py`, decode tok/s, 512 / 4096): stock 35.2 / 32.7; F+C 37.8 / 34.5; +R 36.9 / 33.4
(router kernel: no gain, within noise); +A 40.4 / 37.3; +B 41.0 / 39.0; +G 43.2 / 39.5; +I 43.2 / 39.5.

Profile (`profile_step.py`, 512 context): kernel-launching primitives per decode step 3,292 stock vs 1,489 port (-55%);
synchronous step 31.2 vs 26.9 ms. A step reads ~2.9 GB of weights (dense 1.94, 8 experts 0.57, lm_head 0.41), a
~7-9 ms floor at M1 Max bandwidth, so even the ported step is ~3x the bandwidth floor: dispatch-bound, not
bandwidth-bound (unlike Qwen3.6, where MTP verify cost was the limiter).
(Revised 2026-12-05, last section: the floor was then measured at 8.7 ms, the step is about 18 ms, and the gap is
GPU-side latency of kernels waiting on each other, not CPU dispatch.)

Correctness on real weights:
- Not bitwise: fused matmuls at real widths pick different MLX kernels (same as fused.py on Qwen3.6). Greedy text
  diverges after ~8 tokens on some prompts (0/4 runs identical at 512, 1/3 at 4096).
- Distribution: teacher-forced, 256-token prompt + 64 steps (`kl_check.py`): port vs stock mean KL 0.00516, top-1
  0.984; stock read in 2 chunks vs stock (noise floor) mean KL 0.00503, top-1 0.984. The port sits inside stock's
  own float noise. F alone: 0.00463 / 0.969.
- MTP (mlx-vlm): greedy tokens identical to mlx-vlm plain decode on all 9 comparable runs (blocks 2/3/4 at 512).

mlx-vlm 0.8.3 workarounds (in `bench_vlm.py`, no package edits): its Qwen4 MTP splitter is registered only as
`qwen4_exp`, so `load_drafter()` on this `qwen4_moe` checkpoint silently loads the whole target as the "drafter";
the target's `model_type` label must also read `qwen4_exp_text` for the compatibility check. Without
`--draft-block-size` it crashes reading `config.block_size`.

## What this does not show

- (Superseded later the same day: MTP now runs on the port, see "MTP on the port" below.)
- The fork's 3090 numbers (288.8 / 319.6 tok/s with MTP, 181 without) are not comparable hardware and were not run.
- Agent task quality of Qwen4 vs Qwen3.6 on the 30-task held-out set is not measured.
- oMLX 0.8.5 (which claims Qwen4 support and its own kernels) was not run: building it from source was blocked.

## MTP on the port, a fused mixer, and LiteRT-LM (measured 2026-12-04, later session)

All numbers: M1 Max 64 GB, nothing else running, same prompt text and nonces, 128 tokens, median of warm runs.
Rows that share a "load" were measured in one process on one loaded model, one arm after the other.

| engine | decode 512 | decode 4096 | prefill 512 | prefill 4096 |
|---|---|---|---|---|
| stock mlx-lm (earlier session) | 35.2 | 32.7 | 507 | 572 |
| port, stages F R C A B G I (load 1) | 43.5 | | 498 | |
| + MTP, block 2 / 3 (load 1) | 53.5 / 51.7 | | | |
| port + stage M, the fused mixer (load 2) | **46.4** | **42.4** | 499 | 588 |
| + MTP, block 2 / 3 (load 2) | **55.3** / 53.2 | 41.9 / **45.9** | 509 | 622 |
| + MTP block 2 + 99K draft vocabulary (load 3) | **57.6** | | 504 | |
| LiteRT-LM 0.21.0.dev20261203, Metal (`--backend gpu`), its own 29.4 GB build | **49.0** | **46.0** | 444 | 669 |

Best MLX arm vs stock mlx-lm: +64% at 512 (57.6 vs 35.2), +40% at 4096 (45.9 vs 32.7).
Best MLX arm vs LiteRT-LM: +18% at 512, equal at 4096. Plain decode vs plain decode, LiteRT-LM is 5-8% ahead.

### MTP on the port (`qwen4_mtp.py`, `bench_mtp.py`)

- The head (`mtp.*` tensors, which mlx-lm's loader drops) is rebuilt from mlx-lm's own layer classes; its layer gets
  the same fused projections and kernels as the target's layers.
- Verify: one target forward over [last token, drafts]. In verify mode (`FLAGS["V"]`) the Gated DeltaNet kernel and
  the PLE run one call per token, so the recurrent state after every token exists and a rejected draft costs a
  pick plus a KV trim, not a second forward. Combine and mix kernels take a token row index.
- One GPU sync per round: the target's argmax for every block position and the drafts are evaluated together.
- Acceptance (this prompt, which is Python source): first draft 93-95% at 512 and 98% at 4096; with two drafts
  66-68% of drafts stand at 512 and 88% at 4096. mlx-vlm's own loop accepts the same share on the same prompts
  (209/314 vs 218/329 at block 3), so the head is loaded correctly.
- Cost of a verify forward on the port (`verify_cost.py`, synchronous): 1.25x a decode step for 2 tokens, 1.57x for
  3, at both 512 and 4096 context. Stock mlx-lm: 1.15x and 1.29x of a slower step.
- Draft vocabulary (the fork's 40.5K idea): the head's lm_head reads only the rows of a token subset. With 99,013
  ids (`draft_vocab.json`: every token in this repo's source and docs plus /usr/share/dict/words; the bench prompt
  was not used to build it but is fully covered) block 2 goes 55.3 -> 57.6 with the same acceptance. On text
  outside that vocabulary acceptance would drop; not measured.

Correctness:
- `test_mtp_tiny.py` (tiny model): verify forward bitwise equal to stock at S = 2, 3, 4; rolled-back state bitwise
  equal to stock for every (S, keep); the loop with injected draft errors gives stock's greedy tokens for blocks
  2, 3, 4; a commit that keeps the wrong state is caught.
- Real weights (`kl_check_mtp.py`, teacher-forced, 96 steps, verify blocks of 3 with 1/2/3 kept in turn): mean KL
  0.0092, top-1 0.958 vs one-token decode; the same model with its prompt read in 2 chunks: 0.0272, 0.948.
- Greedy text is not token-identical to plain decode on every run (same tokens in 1 of 3 warm runs at 512, block 2):
  a verify forward of S tokens picks other matmul kernels than S = 1, the same float noise as above.

### Stage M: the GatedResidual in two kernels

`glue_profile.py` and `matmul_floor.py` on the 7-stage port: step 26.3 ms, of which every weight matmul alone is
12.1 ms. By component: mixers 8.5 ms (2.0 matmul), MoE 6.9 (5.8), GDN 4.8 (3.7), attention 3.0 (1.4), PLE 2.1,
lm_head + embedding 1.8, inject 0.4. Dependent kernels cost about 13 us each on top of their work, so the 81
mixers (6 kernels in a chain each) were the largest non-matmul block.

Stage M replaces RMSNorm, weight multiply, down matmul, silu, up matmul and mix with two Metal kernels that read
the same packed 8-bit weights (KD: norm + down + silu/inject; KU: up + sigmoid + mean). 81 mixers in one eval:
42 us each vs 71 us. End to end: 43.5 -> 46.4 tok/s plain, 53.5 -> 55.3 with MTP.

Not bitwise by design (float sums in another order than mlx's matmul kernel):
- `test_mixer_tiny.py`: equal to stock on a tiny model with 8-bit mixers; four kernel mutations each caught.
- `check_mixer_real.py`: all 81 real mixers on real decode states, 0.11% of output elements differ.
- `kl_check.py` with every stage + M: mean KL 0.00483, top-1 1.000 vs stock; stock's 2-chunk noise 0.00503, 0.984.

### LiteRT-LM

- `litert-community/Qwen4-35B-A3B`, one `.litertlm` file, 29,401,530,368 bytes, SHA-256 checked.
  `litert-lm describe`: speculative decoding NO, text backends CPU and GPU, context 262,144.
- `litert-lm benchmark FILE --backend gpu -p 512|4096 -d 128 --runs 3 --prompt <the bench prompt>`; its own
  reported averages after its warm-up. First start 64 s (kernel compile, cached next to the model), then 31 s.
- Not the same weights file as the MLX arm (another quantization, 29.4 vs 35.2 GB) and its benchmark does not
  say whether it decodes greedily. Output quality of the two builds was not compared.

### Is the MLX path fully optimized? No. What was measured to be left at that point

(Items 1 and 2 were then built: see "Pipelined MTP, stage P and stage E" below.)


1. Python graph building is serial in MTP. A synchronous decode step is 24.7 ms at 512 and 30.6 ms at 4096, but
   mlx-lm's pipelined loop gets 21.5 and 23.6 ms per token because it builds step n+1 while the GPU runs step n.
   An MTP round must wait for the acceptance result, so it pays the synchronous cost. That is why block 2 gains
   nothing at 4096. Building the next round ahead on the assumption that every draft stands (93-98% do at block 2)
   would recover it; not built.
2. Glue still in the step after stage M: PLE 2.1 ms (51 n-gram table gathers), attention 1.5 ms beyond its
   matmuls, MoE 1.1 ms, two inject kernels per layer.
3. The matmuls themselves (12 ms): 1.0 GB of the 2.9 GB a step reads is 8-bit Gated DeltaNet projections.
   4-bit there would halve it but changes the model; not a lossless change.
4. Agent task quality of Qwen4 vs Qwen3.6 on the held-out set is still not measured.

## Pipelined MTP, stage P and stage E (measured 2026-12-04, third session)

M1 Max 64 GB, mlx 0.32.5, greedy, 128 tokens, same prompt text and nonces, median of 5 warm runs (LiteRT: its own
average of 3). All rows but the first were taken in one window by `run_final.sh` (19:01 to 19:20), one engine on
the GPU at a time; `results/final2_conditions.log` has the machine load at the start of each arm. The 512 arm was
run twice: the first started while another session's build was winding down (1-minute load 3.1) and read 5%
lower (plain 51.6), so the table uses the second (`final2_512b`, load 2.4).

| engine | decode 512 | decode 4096 | prefill 512 | prefill 4096 |
|---|---|---|---|---|
| stock mlx-lm (first session) | 35.2 | 32.7 | 507 | 572 |
| port, every stage (F R C A B G I M P E), plain decode | **54.3** | **49.4** | 559 | 604 |
| the same without stage E (`--no-router`) | 52.4 | | | |
| + MTP, pipelined, block 2 | **71.8** | 53.8 | 571 | 633 |
| + MTP, pipelined, block 3 | 60.7 | **57.7** | 581 | 635 |
| + MTP, pipelined, adaptive block | 69.9 | 57.5 | 581 | 634 |
| + MTP, pipelined, block 2, 99K draft vocabulary | 74.1 | 55.4 | | |
| + MTP, pipelined, adaptive, 99K draft vocabulary | 71.4 | 60.0 | | |
| LiteRT-LM nightly 0.21.0.dev20261203, `--backend gpu` (no speculative decoding) | 51.1 | 48.4 | 451 | 679 |

- Against stock mlx-lm: 1.54x plain at 512 and 1.51x at 4096; 2.04x and 1.76x with MTP (best block per length).
- Against LiteRT-LM on this machine: plain decode +6% at 512 and +2% at 4096; with MTP +40% at 512 and +19% at
  4096 (+24% with the draft vocabulary). LiteRT prefill is 12% faster at 4096 and 19% slower at 512.
- LiteRT read 49.0 / 46.0 earlier the same day; the re-run in this window is the like-for-like figure.
- MTP acceptance on this prompt (Python source): first draft 90% at 512 and 98% at 4096; block 3 gets 2.28 and
  2.79 tokens per round. Which block wins depends on that, which is what the adaptive arm is for; it is within
  3% of the better fixed block at both lengths.
- MTP output is not token-identical to plain decode (same 128 tokens in 1 of 5 warm runs at 512, 2 of 5 at 4096).
- Limits of the comparison, unchanged: another weights file and quantization on the LiteRT side (29.4 vs 35.2 GB),
  output quality of the two builds not compared, one machine, one kind of prompt, greedy only, oMLX not run.

### Pipelined MTP rounds (`qwen4_mtp.generate_pipelined`)

A synchronous MTP round pays the Python graph build (3.1 to 4.4 ms per target forward, measured) that mlx-lm's plain
loop hides by building step n+1 while the GPU runs step n. `generate_pipelined` does the same for rounds: while the
GPU runs round n it builds round n+1 on the guess that every draft of round n stands. If the guess is wrong it
restores a snapshot of the caches (recurrent states by reference, KV buffers by `mx.array` copy handle), commits
the accepted prefix and rebuilds.
- `test_mtp_tiny.py`: with injected draft errors (never, always, alternate, pseudo-random) and blocks 2, 3, 4 the
  pipelined loop gives stock's greedy tokens; a loop that does not undo the recurrent states is caught.
- Adaptive block (`adaptive_block`): 3 drafts when the measured chance that the second draft stands pays for the
  longer verify (cost ratio 1.33 from `verify_cost.py`), else 2; probes 3 every 8th round.

### Stage P: the n-gram lookup in two kernels

The PLE layer hashed the last 3 tokens with int64 ops and read 16 quantized tables with three gathers and a
dequantize each: 81 kernels, 2.0 ms of a 22 ms step. One Metal kernel per n-gram order now does the hash, the row
lookups and the dequantize for its 8 heads (a kernel binds at most 31 buffers; a head needs 3). In MTP verify the
layer also takes all S tokens in one call and records the state after each token for rollback, where it ran once
per token before.
- `check_ple_real.py`, real tables: 0 of 4,096,000 embedding elements differ from stock (random tokens with EOS
  mixed in, S = 1, 3, 16). Whole layer with its per-token states: bitwise at S = 1 and 2; at S = 3 and 8 about
  0.5% of elements differ by single bf16 steps (which op causes it was not isolated; `kl_check_mtp.py` covers it).
- Time of one PLE call: 1.96 -> 0.69 ms at S = 1; 3.49 -> 0.75 ms at S = 2; 5.31 -> 0.77 ms at S = 3.
- End to end at 512 tokens, same process: plain 46.3 -> 50.5 tok/s, pipelined MTP block 2 about 62 -> 69.3.

### Stage E: router logits from one wide kernel, and three designs that lost

Stock casts x and the 256 x 2048 router weight to float32 every step (the second cast writes 2 MB), then runs the
matmul. Stage E reads both as stored: one simdgroup of 32 threads per expert, `simd_sum`, float32.
Interleaved A/B in one process on real decode at 512 tokens (4 runs each, medians):

| router variant | tok/s | vs stock ops |
|---|---|---|
| stock ops (cast x, cast W, matmul, route kernel) | 52.7 | |
| float32 weight cached once (bitwise) | 53.6 | +1.7% |
| stage E: wide logits kernel + route kernel | 54.6 | +3.6% |
| one kernel for logits + top-8 (one thread per expert) | 46.6 vs 50.0 | -6.8% |
| the same + the shared expert's gate logit in that kernel | 42.1 vs 50.0 | -15.8% |

(The last two rows are from another process, whose stock baseline was 50.0.)
- The one-kernel router is 2.5x faster than stock when 40 of them run independently (0.66 vs 1.67 ms), and slower
  in the real step. In the step each router sits in a dependency chain, so what counts is how long its slowest
  thread runs, not how many kernels there are: a 2048-long loop on one GPU thread is slow, 32 threads x 64 are not.
- Folding the attention-side inject into the kernels that read it (the MLP mixer's two and the combine), bitwise:
  51.7 -> 50.8 tok/s. One custom kernel for the inject instead of two: 52.1 vs 52.1. Neither is kept.
- Down-matmul rows per thread in stage M's first kernel: 2 / 4 / 8 / 16 give 50.8 / 51.4 / 52.1 / 50.3. 8 stays.

Stage E is not bitwise (float32 sum order):
- `test_router_tiny.py`: same expert sets and weights within 1.2e-7 on a tiny model; two kernel mutations caught.
- `check_router_real.py`: 0 of 640 real routings (16 decode steps x 40 layers) pick a different set of 8 experts;
  routing weights within 1.5e-7. End to end over those 16 steps the largest logit difference is 2.0 on a scale of
  22.4, top-1 the same in 16 of 16.
- `kl_check.py` vs stock, 64 teacher-forced steps: every stage with E: mean KL 0.00575, max 0.037, top-1 0.969
  (62 of 64). Without E: 0.00483, 0.037, 1.000. Stock against itself with the prompt read in 2 chunks: 0.00503,
  0.073, 0.984 (63 of 64). So stage E moves the output about as much as stock's own chunking does, and it does
  flip one more near-tie than that chunking in this sample. `bench_mtp.py --no-router` runs without it.
- `kl_check_mtp.py` with every stage (verify blocks of 3, rollback): mean KL 0.0078, top-1 0.969; noise 0.0168, 0.938.

### Where the step time is now (`glue_profile.py`, every stage, 512-token context)

| component | ms | kernels | of which weight matmuls |
|---|---|---|---|
| MoE (router, 8 experts, shared expert) | 6.08 | 440 | 5.79 |
| 81 hyper-connection mixers | 5.11 | 162 | 2.03 |
| Gated DeltaNet, 30 layers | 4.51 | 90 | 3.74 |
| attention, 10 layers | 2.89 | 200 | 1.42 |
| lm_head + embedding | 1.59 | 5 | 1.59 |
| PLE | 0.66 | 30 | 0 |
| inject | 0.47 | 80 | 0 |
| sum | 21.3 | 1007 | 14.6 |

(Before stage E the MoE row was 7.02 ms and 520 kernels: `results/glue_profile_MP.json`. The stock step had 3,292
kernels.) A synchronous target forward now costs 22.3 ms for 1 token, 26.9 for 2, 33.6 for 3 (`verify_cost.py`;
24.7 / 30.8 / 38.9 before stages P and E). `adaptive_block`'s cost ratio (1.33) was not re-tuned to the new 1.25.

Each component was timed alone with no dependency between layers, so the sum is not the step time.
What this says about "fully optimized":
- About two thirds of the step is now mlx's own quantized matmul kernels on the weights the step must read.
  Going below that means faster matmul kernels or fewer bits, not less glue.
- The largest non-matmul block is the mixers (3.1 ms over their matmuls). Three attempts to cut it further in
  this session did not win (rows per thread, see above; per-thread arrays earlier were 2x slower).
- Tried and measured as losses or zero: one-kernel router, shared gate folded into the router, inject folded into
  its readers, one-kernel inject, compiled silu x up for the shared expert.
- Not tried: a kernel-A variant that takes S tokens (verify calls it once per token, 30 small kernels per extra
  token), attention glue (1.5 ms over 10 layers), sampling other than greedy in the MTP loop.
- Still not measured: agent task quality of Qwen4 vs Qwen3.6 on the held-out set.


## Stage X, two neutral fusions, and where the ceiling is (measured 2026-12-05, fourth session)

The question: is there a faster quantized matmul to be had, and what else is left in the decode step?

- One gain: stage X, the experts' two matmuls as direct kernels. Plain decode +2.4 to 4.5% at 512 tokens (five
  measurements) and +2.0 to 2.9% at 4096; pipelined MTP block 2 +5.7 to 6.8% and +2.9 to 4.9%. Bitwise equal to
  the port without it. New headline figures: 55.7 / 50.6 tok/s plain, 76.1 / 60.3 with MTP, LiteRT-LM 51.0 / 47.8.
- Two more exact fusions (stages S and D) take 200 kernels out of the step and do not change its speed.
- A redesign of the mixer kernels lost and was removed. mlx's command-buffer settings change nothing.
- Why: with nothing waiting on them, mlx's quantized matmuls already read the weights at the rate this GPU reads
  memory at all. A step's weights (2.9 GB) take 8.7 ms at that rate; the step takes about 18 ms. The difference
  is not arithmetic and not kernel count: it is what a kernel costs when it must wait for the one before it.
- Prefill was profiled for the first time: 69 to 80% of it is the experts and the Gated DeltaNet blocks, all
  stock mlx kernels. LiteRT-LM is about 10% faster there at 4096 tokens and slower at 512.

Conditions. Other sessions used this Mac throughout (an iOS Simulator on the GPU, builds; 1-minute load 3 to 14).
Every comparison in this section is therefore interleaved in one process (`ab_decode.py`: every variant on the
same nonce prompt, order rotated per rep, first rep dropped, tokens compared) or alternated between processes.
Read the differences, not the absolute tok/s. The one-window table with LiteRT-LM is at the end.

### Stage X: the experts as two direct kernels (kept)

Before, per layer: `gather_qmm` of the fused gate|up weights for the 8 picked experts, a compiled SwiGLU, and a
second `gather_qmm` for the down projection. Stage X is two Metal kernels on the same packed 4-bit bytes: XGU
(gate|up + SwiGLU for every (token, expert) pair) and XDN (down). Both do mlx's `qmv_fast` sums in mlx's order
(16 values per lane per 512-value block, `scale * accum + sum * bias` per row and block, `simd_sum` over 32
lanes), so the output is mlx's bit for bit. What goes away is around the sums: the gather indexing, the [8, 1024]
intermediate written and read back, and one kernel per layer. It also runs in MTP verify mode.

| measurement (decode tok/s) | without X | with X | change |
|---|---|---|---|
| plain, 512, interleaved, 6 reps (`ab_xsd_512`) | 53.6 | 55.7 | +4.0% |
| plain, 512, interleaved, 5 reps, earlier run (`ab_x_512`) | 53.7 | 56.2 | +4.5% |
| plain, 4096, interleaved, 5 reps (`ab_x_4096`) | 49.5 | 50.5 | +2.0% |
| plain, 512, two alternating process pairs (`mtp_x_512a/b`, `mtp_nox_512a/b`) | 53.5, 54.1 | 55.4, 56.1 | +3.6% |
| plain, 4096, the same (`mtp_*_4096a/b`) | 49.3, 49.5 | 51.0, 50.7 | +2.9% |
| pipelined MTP block 2, 512, the same processes | 71.6, 72.1 | 76.9, 76.6 | +6.8% |
| pipelined MTP block 2, 4096, the same processes | 53.4, 53.8 | 56.0, 56.4 | +4.9% |

- Every interleaved rep gave the same 128 tokens with and without X. MTP acceptance is the same in both arms
  (first draft 91% at 512, 98% at 4096; 1.91 and 1.97 tokens per round).
- Rows per simdgroup: XGU 2 hidden units (4 weight rows), XDN 4 rows. XGU with 4 hidden units reads 55.1 against
  56.2 (-2%); XDN with 8 rows 56.0 (equal).
- `test_expert_tiny.py`: bitwise against the gather_qmm path at 1 and 3 tokens, for expert quantization groups of
  64 and 32; six kernel mutations each caught; teacher-forced logits bitwise with X on and off.
- `check_moe_real.py`, real weights and real decode inputs (40 blocks x 16 steps): 0 of 5,242,880 output elements
  differ; verify mode (3 and 8 tokens): 0 of 3,604,480; 16 of 16 teacher-forced steps bitwise. So every KL figure
  in the sections above holds unchanged with stage X.

### Stages S and D: exact, 200 fewer kernels, no speed change (opt-in, off in the benchmarks)

For one decode token. S: the shared expert's gate|up + SwiGLU and the shared-gate logit in one kernel (stock: two
quantized matmuls, a silu and a multiply). D: the 8 experts' down projections, the shared expert's down
projection, the routing-weighted sum, the gated shared term and the inject into the 4 streams in one kernel (one
simdgroup per expert plus one for the shared expert, a threadgroup barrier, then the combine). With both, a MoE
block after the router is 3 kernels where stage X + B has 8.

Bitwise, because `mx.quantized_matmul` runs the `qmv_fast` order for one input vector at these shapes (probed:
`probes/probe_q8.py`; with 2 or more input vectors mlx picks other kernels, so verify mode keeps stage X + B).
`test_shared_tiny.py`: 0 differing elements for S, D and S + D, 12 mutations caught, 24 of 24 teacher-forced
steps bitwise. `check_moe_real.py`: 0 of 5,242,880 for X + S, X + D and X + S + D.

Interleaved on real decode at 512 (`ab_sd_512`, 6 reps): neither 56.0, S 55.9, D 56.1, both 55.7. A second run
(`ab_xsd_512`): 55.7 without, 55.7 with both. At 4096 (`ab_x_4096`): 50.5 and 50.6.

That is the useful part of the result: 200 kernels left the step and its time did not move, so the number of
kernels in the MoE block is not what the block costs.

### What lost

- A mixer redesign (removed; `results/ab_n_512*.json`). The 81 mixers are the largest block of time above their
  matmuls. The same math in a wide layout with no threadgroup barrier (`simd_sum` per down row, one simdgroup per
  few up outputs) was slower in every setting: 55.5 -> 46.1 tok/s as first written, 50.2 at its best setting,
  53.2 with only the up kernel replaced, 26.5 at the widest setting.
- Another lane layout for the expert matmul (`matmul_ceiling.py`, 40 layers of gate|up in one eval): one
  quantization group per lane with scale and bias applied once per row, 2.89 ms against 1.96 ms for mlx's
  interleaved order written the same way.
- mlx's command-buffer settings (`env_sweep.sh`, one process per setting, 6 reps each, `results/env_sweep.log`):
  default 55.2; `MLX_MAX_OPS_PER_BUFFER` 20 / 100 / 300 / 1000: 55.3 / 56.1 / 56.5 / 56.4; 5: 49.2 (-11%);
  `MLX_METAL_FAST_SYNCH` 1 / 0: 56.1 / 56.1. A second round, stopped early because the code under test was edited
  while it ran, read 56.1 for the default. The differences are inside what the load did between processes, so no
  setting is shown to help; only a very small buffer is shown to hurt.

### Final table with stage X (`run_final.sh final3`, 2026-12-05 02:12 to 02:31)

Same protocol as the table in the previous section (greedy, 128 tokens, median of 5 warm runs; LiteRT: its own
average of 3), one engine on the GPU at a time. Not a quiet machine: another session's iOS Simulator was on the
GPU throughout, the 1-minute load was 2.8 to 5.1 at the start of the MLX arms and 7.7 and 6.3 at the start of the
two LiteRT arms (`results/final3_conditions.log`). LiteRT read the same as in last night's quiet window (51.1 /
48.4 decode, 451 / 679 prefill), so the load did not visibly cost it.

| engine | decode 512 | decode 4096 | prefill 512 | prefill 4096 |
|---|---|---|---|---|
| stock mlx-lm (first session, not re-run) | 35.2 | 32.7 | 507 | 572 |
| port, every stage but S and D, plain decode | **55.7** | **50.6** | 507 | 596 |
| the same without stage X (`--no-expert`) | 54.4 | 49.4 | 514 | 601 |
| the same without stage E (`--no-router`) | 53.6 | | | |
| + MTP, pipelined, block 2 | **76.1** | 56.1 | 517 | 627 |
| + MTP, pipelined, block 2, without stage X | 72.0 | 54.5 | | |
| + MTP, pipelined, block 3 | 64.5 | **60.3** | 527 | 633 |
| + MTP, pipelined, adaptive block | 73.5 | 59.8 | 527 | 632 |
| + MTP, pipelined, block 2, 99K draft vocabulary | 78.9 | 57.2 | | |
| + MTP, pipelined, adaptive, 99K draft vocabulary | 76.8 | 62.4 | | |
| LiteRT-LM nightly 0.21.0.dev20261203, `--backend gpu` | 51.0 | 47.8 | 450 | 674 |

- Against stock mlx-lm: 1.58x plain at 512 and 1.55x at 4096; 2.16x and 1.84x with MTP (best block per length).
- Against LiteRT-LM in this window: plain decode +9% at 512 and +6% at 4096; with MTP +49% at 512 and +26% at
  4096 (+55% and +31% with the draft vocabulary). LiteRT prefill is 7 to 13% faster at 4096 and 11 to 15% slower
  at 512 (the range is over our arms).
- Our 512-token prefill reads 9% lower than last night (507 to 527 against 559 to 581). It is the machine, not the
  code: last night's committed code, checked out at 89858a0 and run alternately with the working tree, takes the
  same 1.00 s to the first token (`results/base_vs_cur_512.log`; 0.91 s in last night's quiet window). The same
  runs are a third measurement of stage X against the committed tree: plain 54.4, 53.9 -> 56.3, 56.2 (+3.8%),
  MTP block 2 72.3, 71.8 -> 76.8, 76.7 (+6.5%).
- Limits of the comparison, unchanged: another weights file and quantization on the LiteRT side (29.4 vs 35.2 GB),
  output quality of the two builds not compared, one machine, one kind of prompt, greedy only, oMLX not run.

### Where the decode ceiling is

All measured 2026-12-05 03:12 to 03:17 (load 2.7 to 4.6); logs in `results/` under the script's name.

1. The step is GPU-bound. IOAccelerator "Device Utilization %" sampled during decode: median 95, range 94 to 96
   (0 to 11 before decode started) (`probes/gpu_util.py`). A stack sample taken earlier in the session (not kept
   as a log) showed the Python thread waiting in mlx's `Scheduler::wait_for_capacity`, which holds the caller
   back when too much work is in flight; that fits.
2. Weight bytes a decode step reads (`probes/bytes_by_group.py`, from the safetensors headers):

   | group | MB per token | stored as |
   |---|---|---|
   | Gated DeltaNet projections, 30 layers | 1075.7 | 8-bit |
   | experts, 8 of 256 per layer, 40 layers | 566.2 | 4-bit |
   | lm_head | 413.2 | 6-bit |
   | mixers, 81 | 365.1 | 8-bit |
   | attention, 10 layers | 303.6 | 8-bit |
   | shared expert, 40 layers | 129.8 | 8-bit |
   | router, 40 layers | 41.9 | bf16 |
   | total | 2895.6 | |

3. How fast this GPU reads memory (`probes/read_ceiling.py`: a 1 GiB buffer, each thread sums its own words):
   334 GB/s at 64 words per thread (322 to 334 from 64 to 1024 words), 273 at 4 words, 156 at 4096 words;
   `mx.sum` 340. So 2.9 GB cannot take less than 8.7 ms: about 115 tok/s is the floor for these weights on this
   machine, whatever the kernels. The step takes 18.0 ms.
4. mlx's quantized matmul already runs at that rate when nothing waits on it, and costs more in a chain
   (`probes/chain_latency.py`: 24 different random weight sets per shape, one input vector; "independent" = the
   matmuls of one eval do not depend on each other, "chained" = each reads the previous one's output; us each):

   | 8-bit matmul, rows x inputs | MB | read time at 335 GB/s | independent | chained |
   |---|---|---|---|---|
   | 12352 x 2048 (GDN in-proj) | 26.9 | 80.2 | 83.4 | 82.7 |
   | 2048 x 4096 (GDN out-proj) | 8.9 | 26.6 | 25.5 | 35.3 |
   | 2048 x 2048 (attention projection) | 4.5 | 13.3 | 12.5 | 18.1 |
   | 1024 x 2048 (shared expert gate\|up) | 2.2 | 6.5 | 5.3 | 16.2 |
   | 8192 x 256 (mixer up) | 2.2 | 6.7 | 7.4 | 11.9 |
   | 260 x 8192 (mixer down) | 2.3 | 6.8 | 5.3 | 44.6 |

   (A chained link includes one small kernel that reshapes the output into the next input. The small shapes
   read a little under the 1 GiB rate when independent; 24 sets of 2 MB are not a cold read.) A trivial kernel
   costs 2.5 us per chained link at 2048 threads and 29 us at a million threads; an mlx add of 2048 values 3.8 us.
   The big matmul costs the same either way. The small ones cost 1.4x to 8x more in a chain, and the worst is the
   shape with few output rows and long rows: its work is spread over few threads, so it takes as long as its
   slowest thread however idle the rest of the GPU is. A decode step has 81 matmuls of that shape (the port runs
   its own kernel for them, stage M).
5. Taking components out of the real decode loop (`knockout_profile.py`, every stage including S and D, 512
   tokens, 4 reps; the removed component is replaced by a constant and its inputs are still evaluated):

   | removed | step (ms) | saved (ms) |
   |---|---|---|
   | nothing | 18.00 | |
   | MoE blocks, 40 | 10.56 | 7.44 |
   | mixers, 81 | 11.90 | 6.10 |
   | Gated DeltaNet, 30 | 12.28 | 5.72 |
   | attention-side inject, 40 | 14.90 | 3.11 |
   | attention, 10 | 15.55 | 2.45 |
   | lm_head | 17.60 | 0.40 |
   | PLE | 17.68 | 0.32 |
   | MoE + mixers | 7.14 | 10.86 |
   | GDN + attention | 10.32 | 7.68 |
   | GDN + attention + MoE + mixers | 1.85 | 16.15 |
   | all of the above | 0.40 | 17.61 |

   The single knockouts add up to 25.6 ms, more than the step: taking a component out also breaks the chain
   around it. And the lm_head, which cannot read its 413 MB in under 1.2 ms, shortens the step by only 0.4 ms
   when it goes. So a knockout is not a component's GPU time; I do not have an explanation for the lm_head figure,
   and these numbers rank the components but should not be read as a budget. (An earlier run with a loop that
   waited only on the token is kept as `results/knockout_profile_before_fix.json`; it read within 0.6 ms of this
   one on every row.)
6. A verify forward with stage X (`verify_cost.py --patch`, synchronous): 20.6 ms for 1 token, 24.9 for 2 (1.21x),
   31.0 for 3 (1.51x). Before stage X: 22.3 / 26.9 / 33.6.

What this says about a better matmul, and what is left (the first two points are measurements, the rest is my
reading of them):
- A faster sum is not available. mlx's kernels read at the memory rate; stage X wins by removing work around the
  sums, not by summing faster, and other lane layouts were slower.
- The step is 2.1x its read floor with the GPU 95% busy. Removing 200 kernels (S, D) changed nothing. What did
  help was making one link shorter: stage E (32 threads x 64 values instead of one long loop per expert) and
  stage X (no gather, no intermediate).
- Reading: the gap is latency in the dependency graph, about 970 kernels per step (770 with S and D), most of
  which cannot start before another has ended. That is consistent with every result above but it is inferred
  from timings from the CPU side. A per-kernel GPU trace (Metal System Trace) would show it directly; not done.
- MTP is what already turns this into throughput: a second token in the same forward costs 21% more, not 100%.
- Lever left for plain decode, not built: fewer bytes. The Gated DeltaNet projections are 37% of the bytes at
  8-bit; 4-bit there would take 0.54 GB (1.6 ms at the read rate) off each step. It changes the model's output
  and needs a quality check first.

### Prefill: what it is made of, and LiteRT-LM (measured 2026-12-05 03:23 to 03:35)

At this point nothing in the port was built for prefill (that changed later the same day: see "Prefill: two
stages" at the end). Every custom kernel takes one token (up to 16 in MTP verify), so a prompt forward here is
stock mlx-lm plus stage F's fused matmuls and stage C's compiled chains.

Against LiteRT-LM (final table above): we are 11 to 15% faster at a 512-token prompt and 7 to 13% slower at
4096. A two-point fit of last night's quiet-window figures (559 / 604 against 451 / 679 tok/s) puts LiteRT at
about 0.44 s fixed plus 1.37 ms per token and us at about 0.08 s plus 1.64 ms per token, crossing near 1,300
tokens. That is arithmetic on two points per engine, not a measurement of either cost.

Where our prefill goes (`prefill_profile.py`: one prompt forward from an empty cache, as mlx-lm's prefill loop
runs it, with one component replaced by a constant; 4 reps, baseline runs within 1% of each other):

| | 512 tokens | 2048 tokens |
|---|---|---|
| full forward | 929 ms (551 tok/s) | 3003 ms (682 tok/s) |
| saved without the MoE blocks | 468 ms (50%) | 1028 ms (34%) |
| saved without the experts alone (sort, 2 gather_qmm, SwiGLU, unsort) | 254 ms (27%) | 868 ms (29%) |
| saved without the router alone | 40 ms | -19 ms |
| saved without the shared expert alone | 13 ms | -43 ms |
| saved without the Gated DeltaNet blocks | 249 ms (27%) | 867 ms (29%) |
| saved without attention | 60 ms (6.5%) | 141 ms (4.7%) |
| saved without the PLE | 60 ms (6.5%) | 60 ms (2.0%) |
| saved without the mixers | 26 ms (2.7%) | 140 ms (4.7%) |
| saved without the injects | -40 ms | -234 ms |
| saved without MoE blocks and Gated DeltaNet together | 744 ms (80%) | 2058 ms (69%) |
| saved without all of them | 919 ms | 2973 ms |

- The solid result is the pair: the MoE blocks and the Gated DeltaNet blocks are 69 to 80% of prefill, about
  half each at 2048 tokens. Inside the MoE block it is the experts.
- The method is good to several percent here, not better: taking the injects out makes the forward slower (-4%
  and -8%), and the single knockouts add up to less than the whole (823 of 919 ms, 2002 of 2973 ms). Rows under
  about 8% are not resolved.
- Arithmetic rate. A prompt token touches 2.79e9 weights outside the lm_head (from the bytes table: 1.76e9 8-bit,
  1.01e9 4-bit). At 682 tok/s that is 1.9e12 multiply-adds per second; LiteRT at 674 tok/s on the same
  architecture is at the same rate. Neither engine has a large factor over the other in prefill.

Why LiteRT is cheaper per prompt token: not established. What there is:
- mlx's batched quantized matmul (`qmm_t`, `quantized.h`) rebuilds each 32 x 32 weight tile as floats in
  threadgroup memory and then runs a float block multiply (read from the source).
- ML Drift, LiteRT's GPU backend, describes a separate prefill path: activations quantized to int8 by a dedicated
  kernel, then int8 convolution kernels against pre-quantized weights, with other kernels for decode (section 3.7
  of https://arxiv.org/abs/2505.00232, read 2026-12-05; the paper's own "20% faster prefill than MLX" claim is
  for Gemma2 2B on an M4 Pro and reached me only through a summarised extract). Whether the Qwen4 build uses that
  path is not stated in its release post.
- The two files are different quantizations (29.4 against 35.2 GB).
So the per-token gap is consistent with integer kernels against dequantize-then-float, and equally with anything
else in two different engines. It is about 10%, on the half of the model (experts, Gated DeltaNet) where a
purpose-built batched kernel would be the thing to try. Not built.

Two things that did not matter or went wrong on the way:
- mlx's buffer cache limit: default (60.8 GB), 2 GB and 8 GB give the same prefill (610.4 / 610.9 / 611.3 tok/s)
  and decode (51.3 / 51.1 / 51.2) at 4096 tokens, interleaved in one process (`results/cache_limit_ab_4096.log`).
- The first 2048-token profile was garbage: with the cache uncapped and never cleared between forwards the
  process held 34 GB of weights plus 18 GB of idle buffers, the machine (swap 14.4 of 15.4 GB in use) stalled,
  and forwards took 7 to 70 s where 3.2 s is normal (`results/prefill_profile_2048_swapping.log`,
  `results/prefill_diag.log`). mlx-lm's own generate loop clears the cache and does not hit this. The profiler
  now caps the cache at 2 GB and prints the spread of its baseline runs.

## Prefill: two stages, 22 to 35% faster (measured 2026-12-05 09:30 to 11:05, fifth session)

What changed since the section above ("Nothing in this port was built for prefill"): two prefill stages in
`qwen4_prefill.py`, switched on by `patch(..., Y=True, Q=True)` after a self-test on the real weights at load.

- Through the real entry point (mlx-lm `generate_step`, prompt tokens / time to first token, greedy, same nonce
  prompt for both arms in alternating order, median of 5 warm runs, `results/prefill_ab_bench.json`, 1-minute
  load 3.5 at the start): prefill 523 to 696 tok/s at 512 tokens (x1.33) and 600 to 735 at 4096 (x1.22).
  Plain decode is unchanged (55.4 and 55.2 at 512, 50.5 and 50.0 at 4096). Peak memory is unchanged (35.5 and
  35.6 GB at 512, 37.0 and 37.0 at 4096).
- LiteRT-LM run right after, same session (`results/prefill3_litert_*.log`, load 4.5 and 4.0): prefill 451 and
  679 tok/s, decode 51.3 and 48.3. So prefill is now 54% ahead of LiteRT at 512 tokens and 8% ahead at 4096,
  where it was 7 to 13% behind. Same limits as before: another weights file and quantization, LiteRT's own
  benchmark tool against our time to first token, one machine, one kind of prompt.
- Stage Q is bitwise equal to stock. Stage Y is not: its effect on the output is the size of the difference the
  stock path already has between reading a prompt in one chunk and in two (numbers below). It has not been
  through a task-level eval.

Prompt forward alone, as mlx-lm's prefill loop runs it (`ab_prefill.py`: one model, the stages switched per
forward, one nonce prompt per rep through all four arms in rotated order, median of 5; `results/ab_prefill_v3.json`
and `ab_prefill_v3_odd.json`, load 3.0 to 4.2):

| prompt tokens | both off | Q | Y | Y + Q |
|---|---|---|---|---|
| 300 | 618 ms, 485 tok/s | 519 (x1.07) | 627 (x1.29) | 650 (x1.34) |
| 512 | 935 ms, 547 tok/s | 586 (x1.07) | 691 (x1.26) | 737 (x1.35) |
| 700 | 1137 ms, 616 tok/s | 669 (x1.09) | 663 (x1.08) | 767 (x1.25) |
| 2048 | 3139 ms, 652 tok/s | 721 (x1.11) | 724 (x1.11) | 799 (x1.23) |
| 3000 | 4945 ms, 607 tok/s | 662 (x1.09) | 680 (x1.12) | 744 (x1.23) |
| 4096 | 6443 ms, 636 tok/s | 690 (x1.09) | 705 (x1.11) | 769 (x1.21) |

Cache states after the prompt, against both off: stage Q bitwise equal at all six lengths; stage Y mean abs
diff / mean abs 5.4e-2 to 6.6e-2.

### Stage Q (exact): dequantize, then mlx's float matmul

The finding: for a batch of rows, `x @ mx.dequantize(w, scales, biases).T` gives the same bits as
`mx.quantized_matmul(x, w, scales, biases)` and is faster, with no Metal of ours. Both round the weight to bf16
and sum 8 columns at a time in the same order; the float matmul uses bigger tiles (64 x 64 on this GPU class
against 32 x 32) and dequantizing the whole weight first costs about 3% of the multiply at 2048 rows. Timed alternately on
the model's seven dense weight shapes, random 8-bit weights, 2048 rows (`probes/qmm_lab.py`,
`results/qmm_lab_8bit.log`):

| weight (outputs x inputs) | where | stock | dequantize + float matmul | |
|---|---|---|---|---|
| 12352 x 2048 | Gated DeltaNet in-proj (fused), 30 layers | 18.13 ms | 13.62 ms | x1.33 |
| 9856 x 2048 | attention q, k, v, indexer (fused), 10 layers | 14.57 | 10.95 | x1.33 |
| 2048 x 4096 | Gated DeltaNet and attention out-proj, 40 | 6.18 | 4.71 | x1.31 |
| 1024 x 2048 | shared expert gate, up (fused), 40 | 1.72 | 1.39 | x1.24 |
| 2048 x 512 | shared expert down, 40 | 0.97 | 0.81 | x1.19 |
| 260 x 8192 | mixer down, 80 | 2.05 | 1.78 | x1.15 |
| 8192 x 256 | mixer up, 80 | 1.83 | 1.43 | x1.27 |

In multiply-adds a second on the first shape: stock 2.86e12, this 3.80e12, the float matmul on an already
dequantized weight 3.9e12. A float16 copy of the weights would run at 4.4e12 (another 12%); it is not bitwise,
needs the input in float16 (overflow above 65504) and is not used. Keeping a float copy at all would cost 2
bytes a weight (about 3.5 GB for these shapes); the transient one costs nothing measurable in peak memory.

Where it is not bitwise, and what the stage does about it (`q_ok()`). Each of mlx's two matmuls has special
routes, read from mlx's source (github.com/ml-explore/mlx main, `quantized.cpp` and `matmul.cpp`, fetched
2026-12-05; the installed 0.32.5 behaves as that source says on every case tried):
- The quantized matmul splits its sum over the inputs into partitions when its 32 x 32 tiles number 256 or fewer.
- The float matmul splits when inputs >= max(rows, outputs) and its 16 x 16 tiles number 2048 or fewer (1024 on
  the smaller GPUs).
- The float matmul is a matrix-vector kernel for one output.
The partitions differ between the two ops, so in those cases a few elements in 10,000 differ, and those calls
stay stock. The smallest eligible row counts come out as 256 or 257 for five of the shapes, 513 for the shared
expert's gate, up and 1921 for the mixer down. In a 2048-token chunk 99.9% of the dense multiply-adds go through
stage Q; at 512 tokens 85.6% (`results/q_coverage.log`). Below 256 rows the dequantize costs more than it saves.
The vocabulary head (248320 x 2048) is over a size cap and stays stock; prefill never evaluates it anyway.

Checks:
- `check_prefill_real.py`: every dense weight shape of the real model at 25 row counts on both sides of each
  threshold: bitwise at every eligible one (`results/check_prefill_real.log`). Of the refused calls, most do
  differ, so the rule is needed.
- `selftest()` at load runs every distinct shape at its smallest eligible row count and at 2048 rows and leaves
  the stage off, with a message, if one element differs. It caught the one-output case on its first run: the
  stage reports itself off and the model runs stock, which is the intended failure.
- In the model: cache states bitwise equal at 300, 512, 700, 2048, 3000 and 4096 tokens; KL 0 and top-1 1.000
  over 256 teacher-forced steps at two prompt lengths; greedy output identical to stock in 12 of 12 prompts.
- Not checked: any GPU but this M1 Max. On an M5 mlx takes other kernels on both sides; the self-test decides.

Stage Q reaches the fused projections through `_qmm` and every other quantized linear of the model through a
subclass (`qwen4_kernels.QuantizedLinear`) that `patch()` gives to the model's own instances.

### Stage Y (float): the experts as two direct block-multiply kernels

Stock runs the experts of a prompt chunk as sort by expert, gather rows, `gather_qmm`, SwiGLU, `gather_qmm`,
unsort. Measured on layer 20 at 2048 tokens (16,384 rows): the two matmuls are 98% of the 26.7 ms call. mlx's
sorted gather matmul uses 16 x 32 tiles on every GPU before the M5 and spends 25 to 38% of its time unpacking
4-bit weights into threadgroup memory once per 16 rows; real routing is uneven (median 6 to 21 rows per expert,
a few with about 1000), so larger tiles mostly pad.

Stage Y is mlx's small-batch kernel (`affine_qmv_mma`: packed weights read straight into the 8 x 8 block
multiply, no threadgroup tile) applied per tile of 16 sorted rows of one expert, with the row gather, SwiGLU
and the unsort folded into the two kernels. On real layers the call goes from 29.65 to 19.80 ms (-33%,
`probes/expert_lab.py --stage-y`).

It is not bitwise: the unpacked weight is not rounded to bf16 before the multiply, and the 128 inputs of a block
are summed in a strided order. Against a float32 reference built from the stored scales, stage Y is the closer
of the two (mean abs error / mean abs: layer 3 stock 4.70e-3, stage Y 4.22e-3; layer 20 5.01e-3 and 4.43e-3).

Effect on the model's output, against the difference stock has with itself ("stock, other chunks": both stages
off, the prompt read in two chunks instead of one):

| 256 teacher-forced steps (`kl_check_prefill.py`) | mean KL | max KL | top-1 agreement |
|---|---|---|---|
| 2048-token prompt: stock, other chunks | 0.00503 | 0.088 | 0.973 |
| 2048-token prompt: stage Y | 0.00472 | 0.142 | 0.973 |
| 512-token prompt: stock, other chunks | 0.00567 | 0.159 | 0.988 |
| 512-token prompt: stage Y | 0.00485 | 0.162 | 0.988 |

| greedy, 128 tokens, 6 prompts (`probes/greedy_divergence.py`) | identical to stock |
|---|---|
| 512 tokens: stock, chunks of 256 | 0 of 6 |
| 512 tokens: stages Y + Q | 0 of 6 |
| 4096 tokens: stock, chunks of 1024 | 4 of 6 |
| 4096 tokens: stages Y + Q | 6 of 6 |

So free-running greedy text changes with stage Y in most short-prompt runs, and it changes as often when stock
merely chunks the prompt differently: the model has near-ties at a few steps (the first differences cluster at
tokens 11 to 14, 39 to 50 and 74 to 75 of this text). Small samples: 256 steps on one text at two lengths, and 6
prompts that differ only in a nonce.

One bug on the way, worth knowing for the next kernel: the first version was only 2% faster in the model. The
weight row address was computed inside the column loop from the run-time expert index; hoisting the three base
pointers out of the loop, as mlx's own kernel does, gave the 33%.

### Built and not kept

- mlx's own `qmm_t` on 64 x 64 tiles (the first stage Q): bitwise where stock does not split, 7 to 12% faster.
  Superseded by the float matmul. It also taught the split rule the hard way: it was not bitwise at 64 and 128
  rows on the out-proj (stock splits its sum there), which the first self-test (one shape, 96 rows) did not
  cover. That version was never benchmarked on a chunk that small, so no reported number came from it.
- A dense direct-load kernel in stage Y's layout, for the 8-bit projections: 0.95x stock at 4 accumulator
  fragments a lane and 0.5x at 8 (the register cliff seen with stage Y's 16 x 64 variant). On 4-bit weights it
  is 1.15x and not bitwise. Both in `probes/lab_kernels.py`.
- For the experts: a uniform 32 x 64 tile for `gather_qmm` (bitwise, -12 to -16% on the two matmuls) and 64-row
  tiles for busy experts plus 16-row tiles for the rest (no better than uniform). Superseded by stage Y.

### What is left in prefill

`prefill_profile.py --stages` at 2048 tokens (`results/prefill_profile_2048_stages.log`): the forward is 2509 ms
(816 tok/s; 3003 ms in the profile above, another hour and machine state). Saved without the Gated DeltaNet
blocks 798 ms (32%), without the experts 671 ms (27%), mixers 254 ms, attention 197 ms, PLE 171 ms. As before
the knockouts do not add up and rows under about 8% are not resolved.

- The dense matmuls now run at mlx's float matmul rate. Going further means a faster float matmul than mlx's
  (it reaches about 3.9e12 multiply-adds a second in bf16 on this GPU) or float16 weights (+12%, not exact).
- The experts run at about 2.8e12 on real routing against 3.8e12 for a dense matmul. A gather kernel at the dense
  rate would be worth about 7% of prefill. Not built.

Tests: `test_prefill_tiny.py` (stage Q bitwise on synthetic weights and in a 300-token forward of the tiny
model, with the count of matmuls it actually took; stage Y by tolerance against stock and a float32 reference,
8 mutations each seen; all seven tiny tests pass with the stages on).

## Bitwise against unpatched mlx-lm, two profiles, and four more prefill stages (measured 2026-12-05 11:30 to 13:40, sixth session)

Read this section before any "exact" in the sections above. Until this session "exact" meant bitwise on the
tiny-model tests (a few thousand elements). On the real model the port was not unpatched mlx-lm's bits, and
three of my earlier statements were wrong:

- Stage R (router kernel) was not exact. Its picks matched stock on 1.6 M rows, ties included, but its softmax
  summed the 8 values in one chain and divided, where mlx's softmax kernel sums two lanes of 4 and multiplies by
  the reciprocal: 47% of the routing weights differed in the last float32 bit, and with them every decode step.
  Fixed (the kernel now does mlx's arithmetic): 0 of 1.6 M weights differ on four kinds of input.
- Stage B's combine kernel (and stage D's) was not exact. `acc += float(y) * w` in one statement is contracted
  to a fused multiply-add by the Metal compiler; mlx's separate multiply and sum are not. About 3 outputs per
  million differed by one bf16 step (251 of 86,482,944). Fixed by splitting the statement: 0 differ. The tiny
  tests (8192 elements) could not see it.
- Stage F (fused projections) was not exact from 3 rows up. Per output a fused weight computes the member
  projection's sum, but which of mlx's kernels does it depends on the row count and the number of outputs, and
  fusing changes the number of outputs (`probes/fuse_routes.py`, `results/fuse_routes.log`): the 32-output
  Gated DeltaNet projections b and a, the attention k, v and indexer projections and the shared expert's gate
  and up took another kernel than the fused weight at most row counts from 3 to 512 or more, and the large
  projections at 17 to 64 rows. Decode (1 row) and 2 rows were always the same. Fixed: `_qroute()` mirrors mlx's
  dispatch (quantized.cpp `dispatch_qmm_t`, `use_qmv_mma`, `get_qmv_batch_limit`, `qmm_splitk`, github.com/
  ml-explore/mlx main, read 2026-12-05) and a member whose route is not the fused weight's runs on its own bytes
  (`_qmm_both()`); `selftest_f()` checks that at load on 17 row counts with float32 and bf16 inputs, and stops
  fusing forwards of 2 rows or more if anything differs. The small members are kept as their own arrays (0.1 GB).

### The audit (`exact_audit.py`, `results/exact_audit.log` before the fixes, `exact_audit_fixed.log` after)

The whole model is the test: any element that differs anywhere changes the logits and cache states after it.
Pass 1 runs unpatched mlx-lm (before `patch()`); pass 2 the patched model per set of stages. Compared bitwise:
the last logits and all 102 cache states after prompts of 300 and 2048 tokens, the logits of 48 teacher-forced
decode steps and the cache after them, and one forward of m tokens for 18 values of m from 2 to 513 (decode
and chunks start from the unpatched prompt cache, so a prefill difference cannot hide a decode one).

- Before the fixes: stages F + C alone differed from unpatched in both prompts and every chunk from 3 tokens
  (98 to 102 of 103 arrays), and were the same in decode and at 2 tokens. C alone: the same everywhere. R:
  differed everywhere. Each of I, A, B, G, P, X, X+S, X+D, Q, H, T, K, U: the same as F + C everywhere.
- After the fixes: F + C, F + C + R, and F + C with R, I, A, B, G, P, X, Q, H, T, K, U (also with verify mode,
  and with S and D): the same as unpatched mlx-lm in every test. Not bitwise, by design: M, E (decode) and Y
  (prefill), the three stages labelled float.
- Limits: one text, one machine (M1 Max, mlx 0.32.5), prompts read in mlx-lm's 2048-token chunks, batch 1.
  `_qroute()` is a copy of mlx's rules for GPUs without the M5's matrix kernels; on another GPU or mlx the load
  test decides, and its failure mode is to run member by member (slower, still the right bits).

### Two profiles (`qwen4_kernels.set_profile`, `bench_profiles.py`, `results/bench_profiles_z.{json,log}`)

`exact`: every stage but M, E and Y (stage Z, below, takes the experts of long chunks); output is unpatched
mlx-lm's bits. `fast`: all stages, and stage F fused
at every row count as before. Through mlx-lm's `generate_step`, greedy, 128 tokens, 5 nonce prompts per length
(the same for all three), median; wired limit set as `mlx_lm.stream_generate` sets it; stock measured first in
the same process (the patch is one-way), exact and fast then alternating; 1-minute load 2.1 and 2.2:

| prompt | | prefill tok/s | decode tok/s | peak GB | tokens identical to stock |
|---|---|---|---|---|---|
| 512 | stock mlx-lm | 566 | 39.1 | 34.8 | |
| 512 | exact | 649 (x1.15) | 48.9 (x1.25) | 35.1 | 5 of 5 runs |
| 512 | fast | 771 (x1.36) | 55.6 (x1.42) | 35.0 | 0 of 5 |
| 4096 | stock mlx-lm | 661 | 35.5 | 36.0 | |
| 4096 | exact | 838 (x1.27) | 45.0 (x1.27) | 36.4 | 5 of 5 |
| 4096 | fast | 936 (x1.42) | 50.2 (x1.41) | 36.3 | 2 of 5 |

The run before stage Z existed (`results/bench_profiles.log`, 20 minutes earlier) had exact at 798 tok/s prefill
at 4096 tokens and every other cell within 1% of this table. "Identical" compares 128 greedy tokens; the fast
profile's runs differ from stock from some token on, as the float stages always did.

What the exact profile gives up, measured one stage at a time: decode at 512 tokens (`ab_decode.py`,
`results/ab_decode_exact_vs_fast.json`): without M and E 50.1 against 55.9 tok/s (-10.4%; M alone -7.5%, E alone
-4.2%). Prefill forward (`ab_prefill.py`, `results/ab_prefill_exact_vs_fast.json`): 300 tokens 581 against 717
tok/s, 2048 tokens 831 against 950, 4096 tokens 808 against 921 (stage Y is 13 to 19%). Running the small
members on their own costs 1.3% of prefill at 300 tokens and 3.0% at 2048 (`results/ab_prefill_fuse_cost.json`):
two 32-output matmuls per Gated DeltaNet layer, which stock runs anyway.

### mlx's wired limit: my earlier prefill numbers were measured without it

`mlx_lm.stream_generate` (generate.py, `with wired_limit(model, [stream])`) and the server
(`maybe_set_recommended_wired_limit()`) set mlx's wired limit to the recommended working set (51.84 GB here); a
bare `generate_step` call, which `bench_mtp.py` and the earlier A/Bs used, leaves it at 0. Alternating in one
process through `generate_step`: 512-token prompt, prefill 693.8 (unwired) against 699.4 (wired) tok/s, decode
55.7 against 55.6; 4096-token prompt, prefill 735.9 against 822.1 (+11.7%), decode 50.5 against 49.7. Unwired,
the n-gram lookup of a 2048-token chunk took 159 ms and the experts 969 ms in the synchronous budget; wired 7 ms
and 747 ms. The probes written this session set the limit by default and say so; every prefill number in the
sections above is unwired.

### Four more prefill stages, all bitwise (H, T, K; U built and left off)

`probes/prefill_budget.py` times every component of a prompt forward synchronously (the knockout profile's
numbers did not add up); it overstates the forward by about 14% when wired. At 2048 tokens with Y and Q, in ms:
experts 747, Gated DeltaNet in-proj 407, recurrence 286, out-proj 189, mixers 427 (down 144, up 116, glue 119,
RMSNorm 48), attention 259, MoE glue 90, shared expert 103, routing 53, inject 54, other Gated DeltaNet glue 126,
PLE 38.

- **Stage T**: the Gated DeltaNet recurrence in another thread layout. mlx-lm's kernel fixes its sums by
  construction (chains of 4 neighbouring key columns, then a butterfly over the 32 chains of a row), so any
  layout that keeps them gives the same bits. 8 lanes per row block, each lane holding 16 key columns of 2 value
  rows, keys and queries loaded once per token: 3.5 ms a layer at 2048 tokens against 9.1 ms for the stock
  kernel (`probes/gdn_lab.py`, 14 layouts; the stock kernel's main cost is loading keys and queries twice per
  step). One trap: an output row a layout never writes shows the previous run's correct values, so three
  layouts that skipped rows looked bitwise until the check ran on data the kernel had not seen.
- **Stage K**: stage B's combine kernel and stage G's mixer-tail kernel take any number of rows; K sends prompt
  chunks through them. This is the change that exposed the combine kernel's fused multiply-add.
- **Stage H**: stage P's n-gram hash and lookup kernels for a chunk of any length. Bitwise at 300 to 4096
  tokens; worth about 5 ms a forward once the wired limit is set.
- **Stage U** (off): the Gated DeltaNet glue before and after the recurrence in two kernels. Bitwise, faster in
  isolation (prep 1.21 against 1.51 ms and norm 0.46 against 1.29 ms a layer at 2048 tokens), and no gain in the
  model: x1.002 at 300 tokens, x1.014 at 512, x0.990 at 2048, 8 reps (`results/ab_prefill_u_direct.json`). Not
  explained; left off.

Prompt forward with Y and Q against Y, Q, H, T, K (`results/ab_prefill_v4_exact.log`, before the stage F fix,
wired, every arm's cache states bitwise equal to the first's): 300 tokens 454 to 412 ms (x1.10), 2048 tokens
2383 to 2112 ms (x1.13).

### Stage Z (exact): the experts of a long chunk on mlx's own gather kernel with bigger tiles

mlx runs its sorted gather matmul on tiles of 16 rows x 32 outputs before the M5. Stage Z compiles the same
kernel body from the installed `quantized.h` on 32 x 64 tiles; the tile size does not change any output's sum,
so the bits are stock's. Two limits, both found by measurement:
- mlx only uses that kernel from 4 rows per expert on average (`GatherQMM::eval_gpu`); below, it multiplies row
  by row with other sums. The first load test (64 rows) failed for that reason and left the stage off.
- Every expert's last tile is padded, so 32-row tiles lose on short prompts. Prompt forward with the stage
  against without (`results/ab_prefill_z.json`, `ab_prefill_z_sweep.json`): 300 tokens x0.92, 512 x0.96, 700
  x0.98, 1024 x1.01, 1400 x1.035, 2048 x1.05. It is on from 40 rows per expert (1280 tokens).
Audit with the stage (`results/exact_audit_final.log`): prompts of 300, 1400 and 2048 tokens, decode and 8 chunk
sizes, all the same as unpatched mlx-lm.

### What is left

- Decode: M and E are the 10% between the profiles. Exact versions need mlx's own sum orders (its quantized
  matrix-vector kernel for the mixer's two projections, its float matrix-vector kernel for the router logits).
  Not built.
- Prefill: stage Y is what separates the profiles (13 to 19% of a forward before stage Z, about 9% at 2048
  tokens with it, still 19% at 300 where Z does not apply). An exact kernel that does not pad short experts
  (mixed tile sizes, or the direct layout with mlx's sum order) is not built.
- The experts (747 ms of about 2340 at 2048 tokens) and the dense matmuls (about 1070) are 78% of a prompt
  forward and run at 2.8e12 and 3.9e12 multiply-adds a second; the rest is now glue under 10% in total.
- Not re-measured with this session's changes: MTP decode (`run_final.sh`), LiteRT-LM, KL and greedy checks of
  the fast profile. `bench_mtp.py` still patches without H, T, K and without the wired limit.

Tests: all seven tiny tests pass after the changes (`test_port_tiny.py` now reports prefill and decode max
diff 0 against stock). The audit and `bench_profiles.py` are the checks on the real weights.
