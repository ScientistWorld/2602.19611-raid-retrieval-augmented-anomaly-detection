#!/bin/bash
# End-to-end reproduction of the reference rows (needs one GPU, ~1-2 h).
set -euo pipefail
cd "$(dirname "$0")/.."
test -f data/mvtec_ad/.complete || { echo "run scripts/download.sh first" >&2; exit 1; }
rm -rf outputs/flat_knn outputs/raid_repro outputs/raid_no_filter
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --post-design
