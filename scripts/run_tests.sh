#!/usr/bin/env bash
# Marlin eval runner: codebench 46 + tools 50 per model/config, one shared 3060.
set -u
W=/home/hati/code/llmlab/research-log/marlin
CB=/home/hati/code/llmlab/research-tools/codebench
EK=/home/hati/code/llmlab/research-tools/evalkit
PY=/home/hati/.local/share/evalkit-venv/bin/python
B=http://127.0.0.1:8091
LOG=$W/logs/run_tests.log
log(){ echo "[$(date +%T)] $*" | tee -a "$LOG"; }
cd "$W"
run_model(){
  local model=$1 label=$2 cbout=$3 tkout=$4
  log "START $label"
  MODEL=$model CTX=32768 KV=q8_0 BUDGET=512 SPEC=ngram-simple ./srvctl.sh start "tests-$label" >/dev/null || { log "server failed $label"; return 1; }
  log "server up $label"
  python3 "$CB/run.py" --base "$B" --label "$label" --samples 1 --workers 1 --max-tokens 12000 --out "$CB/results/$cbout" >> "$LOG" 2>&1
  log "codebench done $label: $(python3 "$CB/analyze.py" "$CB/results/$cbout" | head -1)"
  "$PY" "$EK/run.py" --base "$B" --workers 1 --task tools --label "$label" --max-tokens 12000 --out "$EK/results/$tkout" >> "$LOG" 2>&1
  log "tools done $label"
  ./srvctl.sh stop >/dev/null
}
: > "$LOG"
run_model 4b-q4  marlin-4b-q4  marlin-4b-q4.jsonl  marlin-4b-q4-tools.jsonl
run_model 9b-q4  marlin-9b-q4  marlin-9b-q4.jsonl  marlin-9b-q4-tools.jsonl
run_model 4b-iq3 marlin-4b-iq3 marlin-4b-iq3.jsonl marlin-4b-iq3-tools.jsonl
log "ALL DONE"
