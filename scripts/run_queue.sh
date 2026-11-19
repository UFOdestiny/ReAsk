#!/usr/bin/env bash
# Launch one detached queue worker per GPU on the shared job queue (resumable).
#   bash scripts/run_queue.sh main[,heldout,unseen_tasks] [gpus, default 0]
# Comma-separated matrices run in order on every worker (prefixq.pipeline.queue).
# Logs: $EXP_ROOT/logs/queue_<first matrix>_gpu<i>.log
set -eu
source "$(dirname "$0")/env.sh"
MATRICES="${1:?usage: run_queue.sh <matrices: main, heldout, unseen_tasks, comma-separated> [gpus, default 0]}"
GPUS="${2:-0}"
NAME="${MATRICES%%,*}"
for g in ${GPUS//,/ }; do
  CUDA_VISIBLE_DEVICES="$g" nohup "$PY" -m prefixq.pipeline.queue "$MATRICES" > "$EXP_ROOT/logs/queue_${NAME}_gpu${g}.log" 2>&1 &
  echo "worker gpu$g pid $! -> $EXP_ROOT/logs/queue_${NAME}_gpu${g}.log"
  sleep "${QUEUE_START_DELAY:-30}"   # stagger engine start-up
done
