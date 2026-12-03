#!/bin/sh
# Phase 2 development round (seeds 0-2 only) after confirmation-seed training. Exploratory.
cd "$(dirname "$0")/../../.."
L=results/phase2/logs
LOCK=../../.gpu-lock
log() { echo "$(date) $*" >> $L/dev_round.out; }
until [ -f $L/TRAIN_CONFIRM_DONE ]; do sleep 30; done
sleep 5
while [ -f $LOCK ]; do sleep 30; done
echo "bdh-mech-interp" > $LOCK; log "acquired lock"
python3 -u -m scripts.run_phase2 --config configs/phase2/transfer_pilot.yaml round=dev > $L/dev_round.log 2>&1
log "dev round exit $?"
touch $L/DEV_ROUND_DONE
rm -f $LOCK; log "released lock"
