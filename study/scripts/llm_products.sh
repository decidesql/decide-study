#!/usr/bin/env bash
# The three LLMs over every positive/negative decision of Products S, one LLM at a time.
set -uo pipefail
cd "$(dirname "$0")/.."
v=${1:-zero}; c=${2:-8}
for m in gpt-oss-120b llama-4-maverick-17b-128e-fp8 mistral-large-3-675b-2512-fp4; do
  python3 -m decide.llm --suite products_s_reviews --qid positive,negative --llm "$m" --variant "$v" --all \
    --concurrency "$c" > "logs/llm-products-s-$m-$v.log" 2>&1
  echo "llm products s done for $m $v"
done
