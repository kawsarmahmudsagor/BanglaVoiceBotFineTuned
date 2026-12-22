#!/usr/bin/env bash
# Runs text_bench for several LLMs and prints each one's OpenRouter cost. Usage: bench/sweep.sh <outdir> <repeat> <slug>...
set -uo pipefail
out=$1; repeat=$2; shift 2
mkdir -p "$out"
usage() { curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OPENROUTER_API_KEY" | python3 -c "import json,sys;print(json.load(sys.stdin)['data']['usage'])"; }
for llm in "$@"; do
  before=$(usage)
  case $llm in
    gpt-*|nemotron-*|deepseek-*) extra=(--workers 5) ;;
    *) extra=(--workers 1 --set llama_port=8092 --set llama_container=realestate-bench-llama --set llama_ctx=32768) ;;
  esac
  voice/.venv/bin/python -m bench.text_bench --llm "$llm" --repeat "$repeat" --out "$out/$llm.json" "${extra[@]}" ${BENCH_ARGS:-} > "$out/$llm.log" 2>&1
  sleep 20   # OpenRouter's usage counter lags
  echo "$llm $(tail -1 "$out/$llm.log") cost=$(python3 -c "print(round($(usage)-$before,4))")" | tee -a "$out/summary.txt"
done
echo DONE >> "$out/summary.txt"
