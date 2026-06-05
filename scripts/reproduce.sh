#!/bin/bash
set -euo pipefail

cd /home/user
rm -rf outputs/flat_retrieval outputs/raid_repro outputs/raid_hierarchical
if [ "${RESET_SCORES:-1}" = "1" ]; then
  rm -f scoring/scores.json scoring/diagnostics.json
fi

export DATASET_KIND="${DATASET_KIND:-mvtec}"
export DATASET_ROOT="${DATASET_ROOT:-data/mvtec_ad}"
export EXPERIMENT="${EXPERIMENT:-mvtec_bottle_dinov2}"
export EXTRACTOR="${EXTRACTOR:-dinov2}"
export IMAGE_SIZE="${IMAGE_SIZE:-224}"
export TRAIN_LIMIT="${TRAIN_LIMIT:-80}"
export TEST_LIMIT="${TEST_LIMIT:-0}"
export SEMANTIC_PROTOTYPES="${SEMANTIC_PROTOTYPES:-50}"
export K_SEMANTIC="${K_SEMANTIC:-5}"
export K_INSTANCES="${K_INSTANCES:-150}"
export RAID_EPOCHS="${RAID_EPOCHS:-8}"
export RAID_BATCH_SIZE="${RAID_BATCH_SIZE:-4}"
export RAID_LR="${RAID_LR:-1e-3}"
export RAID_RESIDUAL_SCALE="${RAID_RESIDUAL_SCALE:-0.10}"

if [ "$DATASET_KIND" = "mvtec" ]; then
  python -m data.mvtec --root "$DATASET_ROOT" --category "${MVTEC_CATEGORY:-bottle}"
else
  python -m data.synthetic_textures --root "$DATASET_ROOT"
fi
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare
