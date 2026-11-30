#!/usr/bin/env bash
# Pilot calibration runs: every suite packed on 1,000 items, and the two predicate suites isolated on 200
# items, for one model. Usage: scripts/pilot.sh <model>
set -uo pipefail
cd "$(dirname "$0")/.."
m=$1
for s in rt_sentiment reviews_rating dbpedia_l1_choice banking77_choice dbpedia_noul goemotions_noul; do
  python3 -m decide.run --suite $s --n 1000 --model "$m" --mode packed
done
python3 -m decide.run --suite amazon_google_pairs --n 2000 --model "$m" --mode packed
for s in dbpedia_noul goemotions_noul; do
  python3 -m decide.run --suite $s --n 200 --model "$m" --mode isolated
done
echo "pilot done for $m"
