#!/usr/bin/env bash
# After the flash pilot: keep its 40-question packed answers as packed40 and rerun with 8 questions per request.
set -uo pipefail
cd "$(dirname "$0")/.."
m=pplx-decider-flash-v1.2
until grep -q "pilot done for $m" logs/pilot-$m.log; do sleep 15; done
for s in dbpedia_noul goemotions_noul; do
  if [ -d results/raw/$s/$m/packed ] && [ ! -d results/raw/$s/$m/packed40 ]; then mv results/raw/$s/$m/packed results/raw/$s/$m/packed40; fi
  python3 -m decide.run --suite $s --n 1000 --model $m --mode packed --max-questions 8
done
echo "repack done"
