#!/usr/bin/env bash
# SemBench's remaining text queries (and Movie Q5-Q7 pairwise) in DecideSQL: the three decision models one after
# another, then Llama 3.1 405B (token probabilities). Resumable: decisions are kept in the rev1 store and caches.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}
L=results/rev1/bench_v11/logs
for m in pplx-decider-v1.2 pplx-decider-flash-v1.2 elephant-1; do
  $PY -W ignore -m decide.sembench_full --engine "$m" --part new pairwise ecom_q7 > "$L/sembench-$m.log" 2>&1
  echo "sembench done for $m"
done
LL=llm-logprob:llama-3.1-405b-instruct-fp8
$PY -W ignore -m decide.sembench_full --engine $LL --part new > "$L/sembench-llama405b-new.log" 2>&1
echo "sembench done for llama405b new"
$PY -W ignore -m decide.sembench_full --engine $LL --part pairwise > "$L/sembench-llama405b-pairwise.log" 2>&1
echo "sembench done for llama405b pairwise"
$PY -W ignore -m decide.sembench_full --engine $LL --part ecom_q7 > "$L/sembench-llama405b-ecomq7.log" 2>&1
echo "sembench done for llama405b ecom_q7"
