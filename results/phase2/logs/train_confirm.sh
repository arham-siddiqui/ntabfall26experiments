#!/bin/sh
# Phase 2: fresh confirmation seeds (frozen pilot configs). Not analysed until PROTOCOL.md is committed.
cd "$(dirname "$0")/../../.."
L=results/phase2/logs
LOCK=../../.gpu-lock
log() { echo "$(date) $*" >> $L/train_confirm.out; }
while [ -f $LOCK ]; do sleep 30; done
echo "bdh-mech-interp" > $LOCK; log "acquired lock"
for s in 1000 1001; do for a in transformer bdh; do
  python3 -u -m scripts.train --config configs/$a.yaml --seed $s out_dir=results/phase2/models/$a/seed0 > $L/train_${a}_seed$s.log 2>&1
  log "trained $a seed$s (exit $?)"
done; done
touch $L/TRAIN_CONFIRM_DONE
rm -f $LOCK; log "released lock"
