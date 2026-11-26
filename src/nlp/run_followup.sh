#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo_root"
mkdir -p artifacts/nlp/followup/logs
log="artifacts/nlp/followup/logs/run-$(date +%Y%m%d-%H%M%S)-$$.log"
".venv/bin/python" -u -m src.nlp.followup 2>&1 | tee "$log"
