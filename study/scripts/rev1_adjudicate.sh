#!/bin/bash
# Text reference (rev1, frontier area), after both full readers: re-read texts whose reply did not parse (larger
# max_tokens), the first reader's substitute on the texts its API refused, then the adjudicator on every
# disagreement and on the random three-way sample.   scripts/rev1_adjudicate.sh [domains...]
cd "$(dirname "$0")/.."
PY=${PY:-python3}
for d in ${@:-vehicles movies products}; do
  $PY -m decide.annotate --domain $d --role other --model gcp/gemini-3.8-flash --items all --max-tokens 2000 --alloc textref
  $PY -m decide.annotate --domain $d --role other --model azure/gpt-6.1-sol --items all --max-tokens 2000 --alloc textref
  $PY -m decide.annotate --domain $d --role other --model aws/claude-sonnet-5-5 --items refused --alloc textref
  $PY -m decide.annotate --domain $d --role adj --model aws/claude-opus-5-5 --items adjudicate --alloc textref --concurrency 16
done
