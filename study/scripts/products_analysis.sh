#!/usr/bin/env bash
# After the three LLMs' zero-variant answers on Products S are recorded: E2 (engines) and E3 (escalation) for Products.
set -uo pipefail
cd "$(dirname "$0")/.."
while pgrep -f "^python3 -m decide.llm --suite products_s_reviews --qid positive,negative --llm .* --variant zero" > /dev/null; do
  sleep 30
done
python3 -m decide.engines > logs/engines-s-with-products.log 2>&1
echo "engines done"
for pair in "gpt-oss-120b gptoss" "llama-4-maverick-17b-128e-fp8 maverick" "mistral-large-3-675b-2512-fp4 mistral"; do
  set -- $pair
  python3 -m decide.escalate --tier s --oracle gold llm llm_cal --judge-llm "$1" --only products --tag "$2" \
    > "logs/escalate-s-products-$2.log" 2>&1
  echo "escalate products done for $2"
done
echo "products analysis done"
