#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
runtime_python=${MP_PYTHON:-python3}
"$runtime_python" -m unittest discover -s tests -p 'test_model_process_*.py' -v
smoke_store=$(mktemp -d -t model-process-smoke.XXXXXX)
"$runtime_python" scripts/run_model_process_smoke.py --store "$smoke_store"
printf 'Smoke state retained at %s\n' "$smoke_store"
