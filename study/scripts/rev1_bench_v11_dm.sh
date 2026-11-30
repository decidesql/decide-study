#!/usr/bin/env bash
# DecideBench v1.1: the three decision models on the component atoms (brakes, airbags, steering), one after another.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
L=results/rev1/bench_v11/logs
for m in pplx-decider-v1.2 pplx-decider-flash-v1.2 elephant-1; do
  for pass in 1 2; do   # the second pass asks only what the first left unanswered
    $PY -m decide.bench_v11 dm --model "$m" >> "$L/dm-$m.log" 2>&1
  done
  echo "dm done for $m"
done
