#!/usr/bin/env bash
# marlin-srv: start/stop Marlin llama-server on :8091
# usage: [MODEL=4b-q4|4b-iq3|9b-q4] [CTX=16384] [KV=f16|q8_0] [THREADS=8] [UB=512] [BATCH=2048] srvctl.sh start LABEL [extra args...]
#        srvctl.sh stop
set -u
UNIT=marlin-srv
SD=/home/hati/code/llmlab/research-log/marlin
BIN=${BIN:-/home/hati/llama.cpp-q4opt/build-cuda/bin/llama-server}
PORT=${PORT:-8091}
MODEL=${MODEL:-4b-q4}
case "$MODEL" in
  4b-q4)  M=/mnt/ssd/llmlab/models/marlin-4b/Marlin-4B-Q4_K_M.gguf ;;
  4b-iq3) M=/mnt/ssd/llmlab/models/marlin-4b/Marlin-4B-IQ3_M.gguf ;;
  9b-q4)  M=/mnt/ssd/llmlab/models/marlin-9b/Marlin-9B-Q4_K_M.gguf ;;
  *) echo "unknown MODEL=$MODEL"; exit 2 ;;
esac
THREADS=${THREADS:-8}
UB=${UB:-512}
BATCH=${BATCH:-2048}
CTX=${CTX:-16384}
KV=${KV:-f16}
BUDGET=${BUDGET:-512}
FA=${FA:-on}
SPEC=${SPEC:-}
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
wait_free() { for i in $(seq 1 120); do [ "$(gpu_used)" -le 900 ] && return 0; sleep 1; done; return 1; }
if [ "${1:-}" = stop ]; then
  systemctl --user stop "$UNIT" 2>/dev/null || true
  wait_free || true
  echo "stopped gpu=$(gpu_used)MiB"
  exit 0
fi
if [ "${1:-}" = start ]; then shift; fi
LABEL=${1:?label}; shift || true
systemctl --user stop "$UNIT" 2>/dev/null || true
wait_free || { echo "GPU busy: $(gpu_used) MiB"; exit 1; }
mkdir -p "$SD/logs" "$SD/data"
LOG="$SD/logs/srv-$LABEL.log"; : > "$LOG"
KVARGS=(-ctk "$KV" -ctv "$KV")
SPEC_ARGS=(); [ -n "$SPEC" ] && SPEC_ARGS=(--spec-type "$SPEC")
systemd-run --user --unit="$UNIT" --collect -p Type=simple -p LimitMEMLOCK=infinity \
  -p "StandardOutput=append:$LOG" -p "StandardError=append:$LOG" \
  "$BIN" -m "$M" -a marlin -c "$CTX" -np 1 -t "$THREADS" -tb "$THREADS" \
  -ngl 99 --fit off -b "$BATCH" -ub "$UB" -fa "$FA" "${KVARGS[@]}" \
  --jinja --reasoning on --reasoning-format deepseek --reasoning-budget "$BUDGET" "${SPEC_ARGS[@]}" --load-mode mmap \
  --host 127.0.0.1 --port "$PORT" --log-verbosity 3 "$@" >/dev/null
for i in $(seq 1 300); do
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 3 "http://127.0.0.1:$PORT/health" || true)
  [ "$code" = "200" ] && break
  if ! systemctl --user is-active --quiet "$UNIT"; then echo "server died"; tail -60 "$LOG"; exit 1; fi
  sleep 2
done
[ "$code" = "200" ] || { echo "health=$code"; tail -60 "$LOG"; exit 1; }
echo "started $LABEL model=$MODEL ctx=$CTX kv=$KV fa=$FA budget=$BUDGET spec=${SPEC:-none} t=$THREADS ub=$UB batch=$BATCH gpu=$(gpu_used)MiB log=$LOG extra=$*"
