#!/bin/sh
# Sequential GPU queue (MPS runs very inefficiently when jobs share the GPU).
cd "$(dirname "$0")/../../.."
L=results/pilot/logs
until [ -f results/pilot/bdh/seed0/metrics.json ]; do sleep 15; done
python3 -u -m scripts.train --config configs/linear_attention.yaml > $L/linear_attention_seed0.log 2>&1   # resumes from last.pt
python3 -u -m scripts.analyze_activations --config configs/pilot.yaml > $L/analyze_seed0.log 2>&1
python3 -u -m scripts.run_interventions --config configs/pilot.yaml > $L/interventions_seed0.log 2>&1
python3 -u -m scripts.generate_report --run-dir results/pilot > $L/report_seed0.log 2>&1
touch $L/SEED0_DONE
for s in 1 2; do for a in transformer linear_attention; do
  python3 -u -m scripts.train --config configs/$a.yaml --seed $s > $L/${a}_seed$s.log 2>&1; done; done
for s in 1 2; do python3 -u -m scripts.train --config configs/bdh.yaml --seed $s > $L/bdh_seed$s.log 2>&1; done
touch $L/TRAIN_ALL_DONE
