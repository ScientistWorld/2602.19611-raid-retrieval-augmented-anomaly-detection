#!/bin/bash
# End-to-end reproduction of the reference rows (one GPU; RAID training is 100 epochs, ~1.5-3 h).
set -euo pipefail
cd "$(dirname "$0")/.."
test -f data/mvtec_ad/.complete || { echo "run scripts/download.sh first" >&2; exit 1; }
rm -rf outputs/flat_knn outputs/raid_repro outputs/raid_no_filter
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --post-design
