#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
m=$1
until grep -q "nhtsa done for $m" logs/nhtsa-$m.log; do sleep 20; done
python3 -m decide.run --suite movies_s_reviews --n 1000000 --model "$m" --mode packed --max-questions 8
echo "movies done for $m"
