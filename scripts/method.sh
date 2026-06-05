#!/bin/bash
set -euo pipefail

cd /home/user
python -m method.raid_repro.run \
  --dataset "${DATASET_KIND:-synthetic}" \
  --dataset-root "${DATASET_ROOT:-data/synthetic_textures}" \
  --output-dir outputs/raid_repro \
  --raw-output-dir outputs/raid_hierarchical \
  --extractor "${EXTRACTOR:-stats}" \
  --image-size "${IMAGE_SIZE:-224}" \
  --semantic-prototypes "${SEMANTIC_PROTOTYPES:-16}" \
  --k-semantic "${K_SEMANTIC:-5}" \
  --k-instances "${K_INSTANCES:-150}" \
  --train-limit "${TRAIN_LIMIT:-0}" \
  --test-limit "${TEST_LIMIT:-0}" \
  --epochs "${RAID_EPOCHS:-4}" \
  --batch-size "${RAID_BATCH_SIZE:-4}" \
  --lr "${RAID_LR:-1e-3}" \
  --residual-scale "${RAID_RESIDUAL_SCALE:-1.0}"
