# Two Macs: Qwen4 as a layer pipeline over RDMA

`qwen4_pipeline.py` splits the 40 layers across Macs (mlx-lm's `PipelineMixin` layout: rank 0 runs the last
layers). mlx-lm's `qwen4_exp` has no `pipeline()` or `shard()`, upstream or in jundot 7b35ab5. The kernels patch
the layers, so the stock, exact and fast profiles all work per stage. MTP does not (`qwen4_mtp.target_hyper` walks
every layer in one process).

It also fixes a load bug any partial stage hits: `checkpoint.sanitize` decides whether to add 1 to the norm weights
from layer 1's n-gram keys, so a stage without layer 1 loaded 61 norms wrong and generated whitespace. The
pipeline decides it from the whole `model.safetensors.index.json` instead.

## Measured, 14 Dec 2026

Mac mini M4 Pro 24 GB (rank 0, last layers) and MacBook Pro M5 Pro 48 GB (rank 1, first layers, including layer
1's 10 GB of n-gram tables), macOS 27.2, `mlx.launch --backend jaccl`, RDMA over a 20 Gb/s Thunderbolt link (not a
TB5 cable). Checkpoint 1818a05, `pipeline_bench.py`, 128 generated tokens, greedy. Files: `results/pipeline_*.json`.

Decode tok/s (prefill tok/s):

| Setup (mini / MBP layers) | profile | 512 prompt | 4096 prompt | MBP peak |
|---|---|---|---|---|
| MBP alone | stock | 53.1 (1420) | 49.7 (1915) | 35.0 GB |
| 20 / 20 | stock | 43.6 (815) | 40.6 (1155) | 24.6 GB |
| MBP alone | fast | **68.5** (1366) | **62.0** (1655) | 35.0 GB |
| 20 / 20 | fast | 56.9 (923) | 45.4 (1245) | 24.7 GB |
| 14 / 26 | fast | 58.3 (1025) | 54.0 (1581) | 27.8 GB |
| 10 / 30 | fast | 58.7 (1088) | 55.5 (1598) | 29.8 GB |
| 6 / 34 | fast | 55.8 (1170) | 51.4 (1618) | 31.9 GB |

- Two Macs are slower than the M5 Pro alone at every split: decode levels off near 58 tok/s however few layers
  the mini runs, so each token pays a fixed hand-off cost of a few ms, far above the link's 11-17 us round trip.
- The pipeline's use here is memory: the MBP drops from 35 to 25-30 GB. It matters for a model, context or
  batch that does not fit one Mac.
- The stock profile's 40-token greedy text is identical on one Mac and two. The fast profile's matches up to
  its end-of-text token.

Apple's own numbers agree: pipeline "leaves decode speed essentially unchanged", only tensor parallelism speeds
decode up (https://machinelearning.apple.com/research/mlx-distributed-inference). exo's Qwen3.8-Flash-Next
(`qwen4_exp`) on two M3 Ultras: 57.5 tok/s alone, 60.3 tensor parallel, 51.2 pipeline
(https://github.com/exo-explore/exo/pull/2529).

## Running it

1. RDMA on both Macs (Recovery: `rdma_ctl enable`), a Thunderbolt cable between Thunderbolt ports.
2. jaccl needs an IPv4 address on each Thunderbolt RDMA interface (not only on the bridge); until a restart:
   `sudo ifconfig en2 inet 169.254.10.1 netmask 255.255.0.0 alias` (another address on the other Mac).
3. A hostfile (rank 0 first), e.g.
   ```json
   [{"ssh": "127.0.0.1", "ips": ["<mini bridge IP>"], "rdma": [null, "rdma_en2"]},
    {"ssh": "user@<MBP IP>", "ips": ["<MBP IP>"], "rdma": ["rdma_en2", null]}]
   ```
4. The same paths on both Macs (`--cwd`, the model directory, the Python), then:
   ```sh
   mlx.launch --backend jaccl --hostfile hosts.json --cwd <dir> --env PYTHONPATH=<dir> \
       <python> pipeline_bench.py --model <model dir or repo> --profile fast --split 10,30
   ```
   Use long option names: `mlx.launch` takes `-p` as its port.
5. A Mac short of disk can take a stage folder from `pipeline_extract.py` (11 GB for layers 20-39).
