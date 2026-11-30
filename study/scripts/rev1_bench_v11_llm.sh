#!/usr/bin/env bash
# DecideBench v1.1: open LLMs and prompt variants on the five new Vehicles atoms at tier S, one run after another.
# Usage: rev1_bench_v11_llm.sh <concurrency> <model:variant> ...   (resumable: answers are cached per decision)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
L=results/rev1/bench_v11/logs
c=$1; shift
for mv in "$@"; do
  m=${mv%%:*}; v=${mv##*:}
  for pass in 1 2; do   # the second pass retries only the decisions the first could not parse
    $PY -m decide.bench_v11 llm --llm "$m" --variant "$v" --concurrency "$c" >> "$L/llm-$m-$v.log" 2>&1
  done
  echo "llm done for $m $v"
done
