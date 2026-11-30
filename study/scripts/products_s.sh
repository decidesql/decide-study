#!/usr/bin/env bash
# Decision-model tapes for the Products S tier, one model at a time. Waits for any other decide.run on the same
# model (the server is shared).
set -uo pipefail
cd "$(dirname "$0")/.."
for m in elephant-1 pplx-decider-v1.2 pplx-decider-flash-v1.2; do
  while pgrep -f "^python3 -m decide.run .*--model $m " > /dev/null; do sleep 60; done
  python3 -m decide.run --suite products_s_reviews --n 1000000 --model "$m" --mode packed --max-questions 8 > "logs/products-s-$m.log" 2>&1
  echo "products s done for $m"
done
