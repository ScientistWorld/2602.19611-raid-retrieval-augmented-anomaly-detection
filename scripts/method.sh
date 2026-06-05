#!/bin/bash
set -euo pipefail

cd /home/user
python -m method.raid_repro.run \
  --dataset "${DATASET_KIND:-mvtec}" \
  --dataset-root "${DATASET_ROOT:-data/mvtec_ad}" \
  --output-dir outputs/raid_repro \
  --raw-output-dir outputs/raid_hierarchical \
  --extractor "${EXTRACTOR:-dinov2}" \
  --mvtec-category "${MVTEC_CATEGORY:-bottle}" \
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
