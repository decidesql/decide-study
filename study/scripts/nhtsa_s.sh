#!/usr/bin/env bash
# NHTSA tier-S calibration suites for one model, after that model's pilot (and, for flash, its repack) is done.
set -uo pipefail
cd "$(dirname "$0")/.."
m=$1
until grep -q "pilot done for $m" logs/pilot-$m.log; do sleep 20; done
if [ "$m" = pplx-decider-flash-v1.2 ]; then until grep -q "repack done" logs/flash-repack.log; do sleep 20; done; fi
python3 -m decide.run --suite nhtsa_s_atoms --n 1000000 --model "$m" --mode packed --max-questions 8
python3 -m decide.run --suite nhtsa_s_component --n 1000000 --model "$m" --mode packed
echo "nhtsa done for $m"
