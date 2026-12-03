#!/bin/sh
# Restart of the dev round after the prefilter amendment (lock already held by bdh-mech-interp).
cd "$(dirname "$0")/../../.."
L=results/phase2/logs
LOCK=../../.gpu-lock
log() { echo "$(date) $*" >> $L/dev_round.out; }
[ "$(cat $LOCK 2>/dev/null)" = "bdh-mech-interp" ] || { while [ -f $LOCK ]; do sleep 30; done; echo "bdh-mech-interp" > $LOCK; }
log "restart (prefilter amendment)"
mv -f $L/dev_round.log $L/dev_round_attempt1.log 2>/dev/null
caffeinate -i python3 -u -m scripts.run_phase2 --config configs/phase2/transfer_pilot.yaml round=dev > $L/dev_round.log 2>&1
log "dev round exit $?"
touch $L/DEV_ROUND_DONE
rm -f $LOCK; log "released lock"
