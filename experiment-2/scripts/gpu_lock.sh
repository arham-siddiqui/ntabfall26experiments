#!/bin/bash
# Cooperative exclusive-GPU lock shared with the other experiment on this machine.
#   scripts/gpu_lock.sh acquire   # waits until the lock is free, then takes it
#   scripts/gpu_lock.sh release   # releases it if we hold it
LOCK="${GPU_LOCK_FILE:-$(cd "$(dirname "$0")/../.." && pwd)/.gpu-lock}"
OWNER="experiment-2"
case "$1" in
  acquire)
    while [ -e "$LOCK" ] && [ "$(cat "$LOCK" 2>/dev/null | tr -d '[:space:]')" != "$OWNER" ]; do sleep 30; done
    echo "$OWNER" > "$LOCK"; echo "[gpu-lock] acquired $LOCK $(date)";;
  release)
    if [ "$(cat "$LOCK" 2>/dev/null | tr -d '[:space:]')" = "$OWNER" ]; then rm -f "$LOCK"; echo "[gpu-lock] released $(date)"; fi;;
  *) echo "usage: $0 acquire|release"; exit 1;;
esac
