# Qwen4-35B-A3B on MLX (M1 Max 64 GB): speed, and an MLX port of alesha-pro/Strata's CUDA decode work

Started 2026-12-04. Model: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (oQ mixed 4/6/8-bit, 35.2 GB incl. 12.8 GB n-gram
table and the MTP head). Results are filled in below as they are measured; nothing here is cited from a README.

## Setup

Python 3.12 on Apple silicon. The latest numbers are in the last section ("Pipelined MTP, stage P and stage E").

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
git clone https://github.com/ml-explore/mlx-lm vendor/mlx-lm && git -C vendor/mlx-lm checkout 3c5fda5
git -C vendor/mlx-lm apply ../../patches/mlx-lm-3c5fda5-pr2140.diff   # draft PR ml-explore/mlx-lm#2140, applied by hand
.venv/bin/pip install -e vendor/mlx-lm
.venv/bin/python test_port_tiny.py && .venv/bin/python test_mixer_tiny.py     # tiny random models, no download
.venv/bin/python test_router_tiny.py && .venv/bin/python test_mtp_tiny.py
```

With the 35.2 GB checkpoint (`mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) in the Hugging Face cache:

```bash
.venv/bin/python bench_mtp.py MODEL_DIR --label try --ctx 512 --blocks 2 3 --loop pipelined --adaptive
./run_final.sh TAG        # every arm of the final table, plus LiteRT-LM if .venv-litert and its model file exist
```

Files: `qwen4_kernels.py` (the port: `patch(model, ...)`), `gdn_kernel_a.py` (one kernel's source), `qwen4_mtp.py`
(MTP head, verify + rollback, pipelined loop), `qwen4_tok.py` (tokenizer without remote code), `bench*.py`,
`test_*_tiny.py`, `check_*_real.py` and `kl_check*.py` (correctness on real weights), `results/` (every log and
JSON behind the numbers below). `prompt_text.txt` and the logs that echo it hold source text from a private repo.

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

