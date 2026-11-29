#!/bin/bash
# Mac. CPU tests of src/arditi.py on a tiny random Qwen2-VL (no weights or data). Needs torch + transformers, which the
# project .venv does not have; this makes a separate plain venv (not conda) in .venv-test, about 1 GB, gitignored.
#   bash local/test_hooks.sh
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ ! -x "$ROOT/.venv-test/bin/python" ]]; then
    python3 -m venv "$ROOT/.venv-test"
    "$ROOT/.venv-test/bin/pip" install -q torch transformers numpy pandas opencv-python-headless pillow matplotlib
fi
"$ROOT/.venv-test/bin/python" "$ROOT/src/test_arditi_hooks.py" | tail -3
"$ROOT/.venv-test/bin/python" "$ROOT/src/test_arditi_smoke.py" | tail -3
"$ROOT/.venv-test/bin/python" "$ROOT/src/test_patching.py" | grep -E "^  (ok |BAD)|PASS|FAIL"
