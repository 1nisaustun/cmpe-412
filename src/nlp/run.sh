#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo_root"
python="$repo_root/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Create the project .venv using the setup commands in docs/nlp/README.md." >&2
    exit 1
fi
export PATH="$repo_root/.venv/bin:$PATH"
export MPLCONFIGDIR="$repo_root/artifacts/nlp/matplotlib"
export PYTHONUNBUFFERED=1
mkdir -p artifacts/nlp/logs
log="artifacts/nlp/logs/training-$(date +%Y%m%d-%H%M%S)-$$.log"
{
    "$python" -m src.nlp.audit
    "$python" -m src.nlp.benchmark --reuse
    "$python" -m src.nlp.train distilbert
    "$python" -m src.nlp.train bert
    "$python" -m src.nlp.evaluate
    "$python" -m nbconvert --to notebook --execute --output-dir=artifacts/nlp --output="notebook-$$.ipynb" \
        --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=300 \
        notebooks/transformer_classification.ipynb
    mv "artifacts/nlp/notebook-$$.ipynb" notebooks/transformer_classification.ipynb
    echo "Completed. Open notebooks/transformer_classification.ipynb and results/nlp/final/comparison.md."
} 2>&1 | tee "$log"
