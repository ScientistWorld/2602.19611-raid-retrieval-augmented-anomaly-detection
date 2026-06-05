#!/bin/bash
set -euo pipefail

cd /home/user
rm -rf outputs/flat_retrieval outputs/raid_repro outputs/raid_hierarchical scoring/scores.json
python -m data.mvtec --root data/mvtec_ad --category bottle

export DATASET_KIND=mvtec
export DATASET_ROOT=data/mvtec_ad
export EXPERIMENT=mvtec_bottle_dinov2
export EXTRACTOR=dinov2
export IMAGE_SIZE=224
export TRAIN_LIMIT=80
export TEST_LIMIT=0
export SEMANTIC_PROTOTYPES=50
export K_SEMANTIC=5
export K_INSTANCES=150
export RAID_EPOCHS=8
export RAID_BATCH_SIZE=4
export RAID_LR=1e-3
export RAID_RESIDUAL_SCALE=0.10

bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare
