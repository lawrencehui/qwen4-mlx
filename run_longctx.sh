#!/bin/zsh
# Long-context check on a public task: SWE-bench Lite instance pytest-dev__pytest-9359 (a real pytest issue plus
# BM25-retrieved source files, princeton-nlp/SWE-bench_Lite_bm25_27K and SWE-bench_bm25_40K), whole prompt as is:
# about 31.6k and 48.4k Qwen4 tokens. Raw completion (SWE-bench's own text format, the model continues with the patch),
# fresh "[run N]" nonce in front, greedy, 512 generated tokens, 3 runs + 1 warm-up, one engine on the GPU at a time.
#   ./run_longctx.sh ARM [ARM ...]    arms: ours ours_mtp llama llama_mtp1 ollama litert omlx omlx_nomtp omlx_dflash
set -u
cd "$(dirname "$0")"
PY=.venv/bin/python
GGUF=~/.cache/gguf-qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
OLLAMA=~/.cache/rivals/ollama-0.40.21/ollama
M=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp/snapshots/*/ | head -1)
SIZES=(27k 40k)
GEN=512
LOG=results/longctx_conditions.log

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
txt() { echo prompts_swebench/pytest-9359_bm25_$1.txt; }

http_arm() {  # label kind url model -- server command...
  local label=$1 kind=$2 url=$3 model=$4; shift 5
  settle
  { head_line; echo "# server: $*"
    "$@" > results/${label}_server.log 2>&1 &
    local pid=$!
    if wait_up "$url/${HEALTH:-health}"; then
      for s in $SIZES; do
        $PY -u bench_http.py --kind $kind --url $url ${model:+--model} ${model:+$model} --label ${label}_$s \
          --ctx 0 --gen $GEN --runs 3 --num-ctx 65536 --text $(txt $s); echo "exit $?"
      done
    else echo "server did not come up"; tail -20 results/${label}_server.log; fi
    kill $pid; wait $pid 2>/dev/null; sleep 5
  } > results/$label.log 2>&1
  echo "$label: $(head -1 results/$label.log) $(grep -E '^ctx' results/$label.log | tr '\n' ' ')" >> $LOG
}

echo "# queue start $(date '+%F %T')" >> $LOG
for arm in "$@"; do case $arm in
  ours)
    for s in $SIZES; do settle
      { head_line; $PY -u bench_profiles.py "$M" --ctx 0 --gen $GEN --runs 3 --text $(txt $s) --out lc_profiles_$s; echo "exit $?"; } > results/lc_profiles_$s.log 2>&1
      echo "lc_profiles_$s: $(head -1 results/lc_profiles_$s.log)" >> $LOG
    done ;;
  ours_mtp)
    for s in $SIZES; do settle
      { head_line; $PY -u bench_mtp.py "$M" --label lc_mtp_$s --ctx 0 --blocks 2 --loop pipelined --gen $GEN --runs 4 --text $(txt $s); echo "exit $?"; } > results/lc_mtp_$s.log 2>&1
      echo "lc_mtp_$s: $(head -1 results/lc_mtp_$s.log)" >> $LOG
    done ;;
  llama)      http_arm lc_llama openai http://127.0.0.1:18080 "" -- llama-server -m $GGUF --host 127.0.0.1 --port 18080 -c 65536 -ngl 99 -np 1 ;;
  llama_mtp1) http_arm lc_llama_mtp1 openai http://127.0.0.1:18080 "" -- llama-server -m $GGUF --host 127.0.0.1 --port 18080 -c 65536 -ngl 99 -np 1 --spec-type draft-mtp --spec-draft-n-max 1 ;;
  ollama)     HEALTH=api/version http_arm lc_ollama ollama http://127.0.0.1:11500 qwen4:35b-a3b -- env OLLAMA_HOST=127.0.0.1:11500 $OLLAMA serve ;;
  litert)
    for s in $SIZES; do settle
      { head_line; .venv-litert/bin/litert-lm benchmark ~/.cache/litert-qwen4/qwen4-35b-a3b.litertlm --backend gpu -p 0 -d $GEN --runs 3 \
          --max-num-tokens 65536 --prompt "[run 731845992] $(cat $(txt $s))"; echo "exit $?"; } > results/lc_litert_$s.log 2>&1
      echo "lc_litert_$s: $(head -1 results/lc_litert_$s.log) $(grep -E 'speed' results/lc_litert_$s.log | tr '\n' ' ')" >> $LOG
    done ;;
  omlx|omlx_nomtp|omlx_dflash)  # oMLX 0.8.6rc1, see omlx_cfg
    omlx_cfg $arm
    HEALTH=v1/models http_arm lc_$arm openai http://127.0.0.1:18090 qwen4-oq4e -- env OMLX_BASE_PATH=$OMLX_R/home HF_HUB_OFFLINE=1 \
      $OMLX_R/.venv/bin/omlx serve --model-dir $OMLX_R/models --no-hf-cache --host 127.0.0.1 --port 18090 --no-cache ;;
  *) echo "unknown arm $arm" ;;
esac; done
echo "done: $(date '+%H:%M:%S')" >> $LOG
