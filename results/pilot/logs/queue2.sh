#!/bin/sh
# Sequential GPU queue with a shared lock file (../../../../.gpu-lock) negotiated with the experiment-2 agent.
cd "$(dirname "$0")/../../.."
L=results/pilot/logs
LOCK=../.gpu-lock
while pgrep -f "scripts.run_interventions" >/dev/null; do sleep 20; done
python3 -u -m scripts.generate_report --run-dir results/pilot > $L/report_seed0.log 2>&1
touch $L/SEED0_DONE
rm -f $LOCK; echo "$(date) released lock" >> $L/queue2.out
sleep 180   # give the other experiment a chance to take the GPU
while [ -f $LOCK ]; do sleep 30; done
echo "bdh-mech-interp" > $LOCK; echo "$(date) acquired lock" >> $L/queue2.out
for s in 1 2; do for a in transformer linear_attention bdh; do
  python3 -u -m scripts.train --config configs/$a.yaml --seed $s > $L/${a}_seed$s.log 2>&1; done; done
touch $L/TRAIN_ALL_DONE
python3 -u -m scripts.analyze_activations --config configs/pilot.yaml "seeds=[0,1,2]" > $L/analyze_all.log 2>&1
python3 -u -m scripts.run_interventions --config configs/pilot.yaml "seeds=[1,2]" > $L/interventions_seeds12.log 2>&1
python3 -u -m scripts.generate_report --run-dir results/pilot > $L/report_all.log 2>&1
touch $L/ALL_DONE
rm -f $LOCK; echo "$(date) released lock (all done)" >> $L/queue2.out
