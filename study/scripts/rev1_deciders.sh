#!/bin/bash
# Frontier deciders (rev1, frontier area) over every tier-S decision of the seven DecideBench atoms.
#   scripts/rev1_deciders.sh <model> <variant> [concurrency] [items: all|subset]
cd "$(dirname "$0")/.."
PY=${PY:-python3}
$PY -m decide.frontier_deciders --model "$1" --variant "$2" --items "${4:-all}" --alloc deciders --concurrency "${3:-16}"
