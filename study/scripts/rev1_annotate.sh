#!/bin/bash
# Text reference (rev1, frontier area): one reader over every tier-S text of the three domains.
#   scripts/rev1_annotate.sh <model> [reasoning] [items] [concurrency]
cd "$(dirname "$0")/.."
PY=${PY:-python3}
M=$1; R=${2:-low}; I=${3:-all}; C=${4:-16}
for d in vehicles movies products; do
  $PY -m decide.annotate --domain $d --role other --model "$M" --reasoning "$R" --items "$I" --alloc textref --concurrency "$C"
done
