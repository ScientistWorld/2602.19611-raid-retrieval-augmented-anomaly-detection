#!/bin/bash
set -euo pipefail

cd /home/user
mkdir -p scoring
if [ "${RESET_SCORES:-1}" = "1" ]; then
  rm -f scoring/scores_train.json
fi

DATASET_ROOT="${DATASET_ROOT:-data/mvtec_ad}"
EXPERIMENT="${EXPERIMENT:-mvtec_bottle_dinov2}"
OUTPUTS_ROOT="${OUTPUTS_ROOT:-outputs}"

python -m eval.train.evaluate \
  --dataset-root "$DATASET_ROOT" \
  --experiment "$EXPERIMENT" \
  --outputs-root "$OUTPUTS_ROOT" \
  --scores scoring/scores_train.json
