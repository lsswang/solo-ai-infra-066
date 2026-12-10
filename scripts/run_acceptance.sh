#!/usr/bin/env bash
# Clean-build + unit tests + full three-sided acceptance + standalone bench.
# Usage: bash scripts/run_acceptance.sh
set -euo pipefail

cd "$(dirname "$0")/.."

echo "################################################################"
echo "# 1/4 clean build of the native machine-code extension"
echo "################################################################"
make clean
make

echo "################################################################"
echo "# 2/4 pytest (semantics, strides, big-int, dispatch, archive)"
echo "################################################################"
python3 -m pytest -q

echo "################################################################"
echo "# 3/4 three-sided acceptance (zero deviation + desk + gates)"
echo "################################################################"
python3 -m yardnet.verify

echo "################################################################"
echo "# 4/4 standalone hot benchmark (five-run median, both layouts)"
echo "################################################################"
python3 -m yardnet.bench --json bench_result.json

echo "ACCEPTANCE PIPELINE COMPLETE"
