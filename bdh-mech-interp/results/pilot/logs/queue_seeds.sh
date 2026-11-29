#!/bin/sh
# queue: confirmatory seeds 1,2 (runs after the seed-0 runs of the same chain finish)
cd "$(dirname "$0")/../../.."
chain=$1
if [ "$chain" = bdh ]; then
  until [ -f results/pilot/bdh/seed0/metrics.json ]; do sleep 20; done
  for s in 1 2; do python3 -u -m scripts.train --config configs/bdh.yaml --seed $s > results/pilot/logs/bdh_seed$s.log 2>&1; done
else
  until [ -f results/pilot/linear_attention/seed0/metrics.json ]; do sleep 20; done
  for s in 1 2; do for a in transformer linear_attention; do
    python3 -u -m scripts.train --config configs/$a.yaml --seed $s > results/pilot/logs/${a}_seed$s.log 2>&1; done; done
fi
