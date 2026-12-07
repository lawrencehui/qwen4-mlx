#!/bin/zsh
# The published comparison, one engine on the GPU at a time, in one window, on a prompt anyone can reproduce
# (prompt_public.txt: the first 40,000 bytes of this repo's qwen4_kernels.py, 13,168 tokens, so a 4096-token
# prompt never repeats itself; a repeating prompt turns decode into copying and inflates MTP's acceptance).
#   1. stock mlx-lm, exact profile, fast profile    bench_profiles.py (wired limit set, 5 runs + 1 warm-up)
#   2. fast profile + pipelined MTP, block 2 and 3  bench_mtp.py (wired limit set, 6 runs, first dropped)
#   3. LiteRT-LM, Metal backend                     its own benchmark tool, 3 runs
# Before every arm, waits (up to 15 minutes) for a 1-minute load under 3 and no rustc. Every arm's log starts with the load.
#   ./run_publish.sh [TAG]      writes results/<TAG>_*.{json,log}   (TAG defaults to pub)
set -u
cd "$(dirname "$0")"
TAG=${1:-pub}
M=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots/*/ | head -1)
LRT=~/.cache/litert-qwen4/qwen4-35b-a3b.litertlm
PY=.venv/bin/python
TEXT=prompt_public.txt

quiet() {
  local load=$(sysctl -n vm.loadavg | awk '{print $2}')
  ! pgrep -x rustc >/dev/null && (( $(echo "$load < 3" | bc) ))
}
settle() { for i in {1..45}; do if quiet; then break; fi; sleep 20; done; }
settle
head_line() { echo "# $(date '+%H:%M:%S') $(uptime | sed 's/.*load/load/'); rustc: $(pgrep -x rustc | wc -l | tr -d ' ')"; }
echo "start: $(head_line)" > results/${TAG}_conditions.log

settle
{ head_line; $PY -u bench_profiles.py "$M" --text $TEXT --out ${TAG}_profiles; echo "exit $?"; } > results/${TAG}_profiles.log 2>&1
echo "${TAG}_profiles: $(head -1 results/${TAG}_profiles.log)" >> results/${TAG}_conditions.log

for n in 512 4096; do
  label=${TAG}_mtp_$n
  settle
  { head_line; $PY -u bench_mtp.py "$M" --label $label --ctx $n --blocks 2 3 --loop pipelined --runs 6 --text $TEXT
    echo "exit $?"; } > results/$label.log 2>&1
  echo "$label: $(head -1 results/$label.log)" >> results/${TAG}_conditions.log
done

PROMPT="[run 731845992] $(cat $TEXT)"
for n in 512 4096; do
  label=${TAG}_litert_$n
  settle
  { head_line; .venv-litert/bin/litert-lm benchmark "$LRT" --backend gpu -p $n -d 128 --runs 3 --prompt "$PROMPT"
    echo "exit $?"; } > results/$label.log 2>&1
  echo "$label: $(head -1 results/$label.log)" >> results/${TAG}_conditions.log
done
echo "done: $(date '+%H:%M:%S')" >> results/${TAG}_conditions.log
