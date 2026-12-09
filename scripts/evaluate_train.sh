#!/bin/bash
# Visible slice: scores every submission directory under outputs/ against
# eval/train/gt and writes scoring/scores_train.json (overwritten).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
python -m eval.train.evaluate --outputs-root "${OUTPUTS_ROOT:-outputs}" --scores scoring/scores_train.json
