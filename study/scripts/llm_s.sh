#!/usr/bin/env bash
# One LLM over every decision of DecideBench S (Vehicles: 4 atoms x 5,968 complaints; Movies: 9,800 reviews).
set -uo pipefail
cd "$(dirname "$0")/.."
m=$1; c=${2:-24}; v=${3:-zero}
python3 -m decide.llm --suite movies_s_reviews --qid positive --llm "$m" --variant "$v" --all --concurrency "$c"
python3 -m decide.llm --suite nhtsa_s_atoms --qid fire,crash,injury,towed --llm "$m" --variant "$v" --all --concurrency "$c"
echo "llm s done for $m $v"
