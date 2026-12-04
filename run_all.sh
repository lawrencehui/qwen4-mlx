#!/bin/zsh
# Every Qwen4-35B-A3B measurement, one model in memory at a time (benchmark protocol). Logs to results/*.log.
set -u
cd "$(dirname "$0")"
M=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots/*/ | head -1)
mkdir -p results
step() { echo "=== $1 $(date +%H:%M:%S)"; }

step "correctness: stock vs full port, real weights"
.venv/bin/python -u check_patch.py "$M" > results/check_patch.log 2>&1; echo "exit $?"; tail -4 results/check_patch.log

step "ablation, 512-token prompt"
.venv/bin/python -u ablate.py "$M" --ctx 512 > results/ablate_512.log 2>&1; echo "exit $?"; grep -E "decode|identical" results/ablate_512.log

step "ablation, 4096-token prompt"
.venv/bin/python -u ablate.py "$M" --ctx 4096 --runs 3 > results/ablate_4096.log 2>&1; echo "exit $?"; grep -E "decode|identical" results/ablate_4096.log

step "mlx-vlm 0.8.3 plain decode"
.venv-vlm/bin/python -u bench_vlm.py "$M" --label qwen4-vlm-ar > results/qwen4-vlm-ar.log 2>&1; echo "exit $?"; grep -E "^(512|4096) " results/qwen4-vlm-ar.log

step "mlx-vlm 0.8.3 native MTP"
.venv-vlm/bin/python -u bench_vlm.py "$M" --label qwen4-vlm-mtp --mtp > results/qwen4-vlm-mtp.log 2>&1; echo "exit $?"; grep -E "drafter|^(512|4096) " results/qwen4-vlm-mtp.log

step "profile stock"
.venv/bin/python -u profile_step.py "$M" --tag stock > results/profile_stock.log 2>&1; echo "exit $?"; grep -E "kernel-launching|sync decode|bytes/step" results/profile_stock.log

step "profile port"
.venv/bin/python -u profile_step.py "$M" --tag port --patch qwen4_kernels > results/profile_port.log 2>&1; echo "exit $?"; grep -E "kernel-launching|sync decode|bytes/step" results/profile_port.log
step "done"
