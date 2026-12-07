#!/bin/zsh
# Rival engines on the same Mac, prompts and settings as run_publish.sh, one engine on the GPU at a time.
#   ./run_rivals.sh ARM [ARM ...]     arms: llamabench llama llama_mtp1 llama_mtp2 ollama sinter sinter_mtp stock_4bittext omlx omlx_nomtp omlx_dflash
# Each HTTP arm starts its server bound to 127.0.0.1, waits for it, runs bench_http.py (512 and 4096 tokens,
# greedy, 128 generated, 5 runs + 1 warm-up, fresh nonce per prompt), then stops the server.
# Before every arm waits (up to 15 minutes) for a 1-minute load under 3 and no rustc; each log starts with the load.
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
GGUF=~/.cache/gguf-qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
OLLAMA=~/.cache/rivals/ollama-0.40.21/ollama
SINTER=~/.cache/rivals/sinter/target/release/sinter
T4=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit-text/snapshots/*/ 2>/dev/null | head -1)

# oMLX: $OMLX_R/models/qwen4-oq4e is a link to the oQ4e-mtp snapshot 1818a05; settings live in $OMLX_R/home.
# omlx = its defaults for Qwen4 (Lightning MTP on); omlx_nomtp = MTP off; omlx_dflash = DFlash with the
# RadixArk/Qwen4-35B-A3B-Dflash2 drafter (162f0a5). trust_remote_code is needed for the checkpoint's tokenizer code.
OMLX_R=~/.cache/rivals/omlx-0.8.6rc1
DFLASH=~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
omlx_cfg() {
  $PY - "$OMLX_R/home/model_settings.json" "$1" "$DFLASH" <<'EOF'
import json, pathlib, sys
f, arm, dflash = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
d = json.loads(f.read_text()) if f.exists() else {"version": 3, "models": {}}
m = d["models"].setdefault("qwen4-oq4e", {})
m.update(trust_remote_code=True, mtp_enabled=arm == "omlx", dflash_enabled=arm == "omlx_dflash",
         dflash_draft_model=dflash if arm == "omlx_dflash" else None)
f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(d, indent=2))
print(f"omlx_cfg {arm}: mtp_enabled={m['mtp_enabled']} dflash_enabled={m['dflash_enabled']}")
EOF
}

quiet() { local load=$(sysctl -n vm.loadavg | awk '{print $2}'); ! pgrep -x rustc >/dev/null && (( $(echo "$load < 3" | bc) )); }
settle() { for i in {1..45}; do if quiet; then break; fi; sleep 20; done; }
head_line() { echo "# $(date '+%H:%M:%S') $(uptime | sed 's/.*load/load/'); rustc: $(pgrep -x rustc | wc -l | tr -d ' ')"; }
wait_up() { for i in {1..180}; do curl -sf "$1" >/dev/null && return 0; sleep 2; done; return 1; }

http_arm() {  # label kind url model -- server command...
  local label=$1 kind=$2 url=$3 model=$4; shift 5
  settle
  { head_line; echo "# server: $*"
    "$@" > results/${label}_server.log 2>&1 &
    local pid=$!
    if wait_up "$url/${HEALTH:-health}"; then
      $PY -u bench_http.py --kind $kind --url $url ${model:+--model} ${model:+$model} --label $label; echo "exit $?"
    else echo "server did not come up"; tail -20 results/${label}_server.log; fi
    kill $pid; wait $pid 2>/dev/null; sleep 5
  } > results/$label.log 2>&1
  echo "$label: $(head -1 results/$label.log) $(grep -E '^ctx' results/$label.log | tr '\n' ' ')" >> results/rivals_conditions.log
}

for arm in "$@"; do case $arm in
  llamabench)
    settle
    { head_line; llama-bench -m $GGUF -p 512,4096 -n 0 -r 5 -o md; llama-bench -m $GGUF -p 0 -n 128 -d 512,4096 -r 5 -o md; echo "exit $?"; } > results/rival_llamabench.log 2>&1
    echo "llamabench: $(head -1 results/rival_llamabench.log)" >> results/rivals_conditions.log ;;
  llama)      http_arm rival_llama openai http://127.0.0.1:18080 "" -- llama-server -m $GGUF --host 127.0.0.1 --port 18080 -c 8192 -ngl 99 -np 1 ;;
  llama_mtp1) http_arm rival_llama_mtp1 openai http://127.0.0.1:18080 "" -- llama-server -m $GGUF --host 127.0.0.1 --port 18080 -c 8192 -ngl 99 -np 1 --spec-type draft-mtp --spec-draft-n-max 1 ;;
  llama_mtp2) http_arm rival_llama_mtp2 openai http://127.0.0.1:18080 "" -- llama-server -m $GGUF --host 127.0.0.1 --port 18080 -c 8192 -ngl 99 -np 1 --spec-type draft-mtp --spec-draft-n-max 2 ;;
  ollama)     HEALTH=api/version http_arm rival_ollama ollama http://127.0.0.1:11500 qwen4:35b-a3b -- env OLLAMA_HOST=127.0.0.1:11500 $OLLAMA serve ;;
  sinter)     http_arm rival_sinter openai http://127.0.0.1:18089 "" -- $SINTER serve --model $T4 --host 127.0.0.1 --port 18089 --max-batch 1 --no-disk-prefix-cache --idle-unload-secs 0 ;;
  sinter_mtp) http_arm rival_sinter_mtp openai http://127.0.0.1:18089 "" -- $SINTER serve --model $T4 --mtp ${SINTER_MTP:-} --host 127.0.0.1 --port 18089 --max-batch 1 --no-disk-prefix-cache --idle-unload-secs 0 ;;
  stock_4bittext)
    settle
    { head_line; $PY -u bench_profiles.py "$T4" --text prompt_public.txt --out rival_4bittext_profiles; echo "exit $?"; } > results/rival_4bittext_profiles.log 2>&1
    echo "stock_4bittext: $(head -1 results/rival_4bittext_profiles.log)" >> results/rivals_conditions.log ;;
  ours_mtp4096)  # quiet re-run of run_publish.sh's MTP 4096 arm
    M=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots/*/ | head -1)
    settle
    { head_line; $PY -u bench_mtp.py "$M" --label pub2_mtp_4096 --ctx 4096 --blocks 2 3 --loop pipelined --runs 6 --text prompt_public.txt; echo "exit $?"; } > results/pub2_mtp_4096.log 2>&1
    echo "pub2_mtp_4096: $(head -1 results/pub2_mtp_4096.log)" >> results/rivals_conditions.log ;;
  litert512|litert4096)  # quiet re-run of run_publish.sh's LiteRT arms
    n=${arm#litert}; settle
    { head_line; .venv-litert/bin/litert-lm benchmark ~/.cache/litert-qwen4/qwen4-35b-a3b.litertlm --backend gpu -p $n -d 128 --runs 3 --prompt "[run 731845992] $(cat prompt_public.txt)"; echo "exit $?"; } > results/pub2_litert_$n.log 2>&1
    echo "pub2_litert_$n: $(head -1 results/pub2_litert_$n.log)" >> results/rivals_conditions.log ;;
  omlx|omlx_nomtp|omlx_dflash)  # oMLX 0.8.6rc1 (release wheel), pinned oQ4e-mtp snapshot; see omlx_cfg
    omlx_cfg $arm
    HEALTH=v1/models http_arm rival_$arm openai http://127.0.0.1:18090 qwen4-oq4e -- env OMLX_BASE_PATH=$OMLX_R/home HF_HUB_OFFLINE=1 \
      $OMLX_R/.venv/bin/omlx serve --model-dir $OMLX_R/models --no-hf-cache --host 127.0.0.1 --port 18090 --no-cache ;;
  *) echo "unknown arm $arm" ;;
esac; done
echo "done: $(date '+%H:%M:%S')" >> results/rivals_conditions.log
