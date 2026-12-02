#!/bin/sh
# Phase 2 confirmation round (protocol frozen at 30698bb). Runs once.
cd "$(dirname "$0")/../../.."
L=results/phase2/logs
LOCK=../../.gpu-lock
log() { echo "$(date) $*" >> $L/confirm_round.out; }
while [ -f $LOCK ]; do sleep 30; done
echo "bdh-mech-interp" > $LOCK; log "acquired lock"
caffeinate -i python3 -u -m scripts.run_phase2 --config configs/phase2/transfer_pilot.yaml round=confirm > $L/confirm_round.log 2>&1
log "confirm round exit $?"
rm -f $LOCK; log "released lock"
python3 -m scripts.generate_phase2_report --run-dir results/phase2/pilot >> $L/confirm_round.log 2>&1
log "report exit $?"
touch $L/CONFIRM_ROUND_DONE
