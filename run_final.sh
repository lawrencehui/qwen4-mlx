#!/bin/zsh
# Final timings, one engine on the GPU at a time: the port with every stage but S and D (plain decode, pipelined
# MTP at block 2 / 3 / adaptive, with and without the draft vocabulary, without stage E, without stage X, without
# the prefill stages Y and Q) and LiteRT-LM, 512- and 4096-token prompts.
# Waits (up to 15 minutes) for the machine to be quiet first: no rustc and a 1-minute load under 4.
# Every arm's log starts with the load at that moment, so a noisy run can be told from a quiet one.
#   ./run_final.sh [TAG]      writes results/<TAG>_*.{json,log}   (TAG defaults to final2)
set -u
cd "$(dirname "$0")"
TAG=${1:-final2}
M=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots/*/ | head -1)
LRT=~/.cache/litert-qwen4/qwen4-35b-a3b.litertlm
PY=.venv/bin/python

quiet() {
  local load=$(sysctl -n vm.loadavg | awk '{print $2}')
  ! pgrep -x rustc >/dev/null && (( $(echo "$load < 4" | bc) ))
}
for i in {1..45}; do
  if quiet; then break; fi
  sleep 20
done
echo "start: $(date '+%H:%M:%S') $(uptime | sed 's/.*load/load/'); rustc running: $(pgrep -x rustc | wc -l | tr -d ' ')" > results/${TAG}_conditions.log

arm() {  # label, then bench_mtp arguments
  local label=$1; shift
  { echo "# $(date '+%H:%M:%S') $(uptime | sed 's/.*load/load/'); rustc: $(pgrep -x rustc | wc -l | tr -d ' ')"
    $PY -u bench_mtp.py "$M" --label "$label" "$@"; echo "exit $?"; } > results/$label.log 2>&1
  echo "$label: $(head -1 results/$label.log)" >> results/${TAG}_conditions.log
}
arm ${TAG}_512 --ctx 512 --blocks 2 3 --loop pipelined --adaptive --runs 6
arm ${TAG}_4096 --ctx 4096 --blocks 2 3 --loop pipelined --adaptive --runs 6
arm ${TAG}_512_vocab --ctx 512 --blocks 2 --loop pipelined --adaptive --runs 6 --vocab draft_vocab.json
arm ${TAG}_4096_vocab --ctx 4096 --blocks 2 --loop pipelined --adaptive --runs 6 --vocab draft_vocab.json
arm ${TAG}_512_norouter --ctx 512 --blocks 2 --loop pipelined --runs 6 --no-router
arm ${TAG}_512_noexpert --ctx 512 --blocks 2 --loop pipelined --runs 6 --no-expert
arm ${TAG}_4096_noexpert --ctx 4096 --blocks 2 --loop pipelined --runs 6 --no-expert
arm ${TAG}_512_noprefill --ctx 512 --blocks 2 --loop pipelined --runs 6 --no-prefill
arm ${TAG}_4096_noprefill --ctx 4096 --blocks 2 --loop pipelined --runs 6 --no-prefill

PROMPT="[run 731845992] $(cat prompt_text.txt)"
for n in 512 4096; do
  label=${TAG}_litert_$n
  { echo "# $(date '+%H:%M:%S') $(uptime | sed 's/.*load/load/'); rustc: $(pgrep -x rustc | wc -l | tr -d ' ')"
    .venv-litert/bin/litert-lm benchmark "$LRT" --backend gpu -p $n -d 128 --runs 3 --prompt "$PROMPT"
    echo "exit $?"; } > results/$label.log 2>&1
  echo "$label: $(head -1 results/$label.log)" >> results/${TAG}_conditions.log
done
echo "done: $(date '+%H:%M:%S')" >> results/${TAG}_conditions.log
