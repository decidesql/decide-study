#!/usr/bin/env bash
# E4: SemBench's text queries in DecideSQL (decide/sembench.py), one decision model after another. The server is
# shared: before each model, wait until no other recording run (decide.run) or SemBench run uses it.
#   scripts/sembench.sh pplx-decider-v1.2 pplx-decider-flash-v1.2
set -uo pipefail
cd "$(dirname "$0")/.."
busy() { pgrep -f "decide.run .*--model $1( |$)" >/dev/null || pgrep -f "decide.sembench --engine $1 " >/dev/null; }
for m in "$@"; do
  while busy "$m"; do sleep 60; done
  python3 -m decide.sembench --engine "$m" --part movie cars > "logs/sembench-$m.log" 2>&1
  if [ "$m" = "pplx-decider-v1.2" ]; then
    python3 -m decide.sembench --engine "$m" --part pairwise > "logs/sembench-$m-pairwise.log" 2>&1
  fi
  echo "sembench done for $m"
done
