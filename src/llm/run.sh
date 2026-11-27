#!/usr/bin/env bash
# Runs both LLM experiments (resumable), then the evaluation. Usage: bash src/llm/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
model="${LLM_MODEL:-qwen2.5:3b}"
tag="${model//:/-}"
python3 -m src.llm.run_experiment --mode zero_shot --model "$model" --name "${tag}_zero_shot"
python3 -m src.llm.run_experiment --mode few_shot  --model "$model" --name "${tag}_few_shot"
python3 -m src.llm.evaluate
