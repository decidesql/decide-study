#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
m=$1
until grep -q "movies done for $m" logs/movies-$m.log; do sleep 20; done
python3 -m decide.run --suite nhtsa_m_atoms --n 10000000 --model "$m" --mode packed --max-questions 8 --shard-requests 1024
echo "nhtsa m done for $m"
