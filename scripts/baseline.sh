#!/bin/bash
set -euo pipefail

cd /home/user
python -m baseline.flat_retrieval \
  --dataset "${DATASET_KIND:-mvtec}" \
  --dataset-root "${DATASET_ROOT:-data/mvtec_ad}" \
  --extractor "${EXTRACTOR:-dinov2}" \
  --mvtec-category "${MVTEC_CATEGORY:-bottle}" \
  --image-size "${IMAGE_SIZE:-224}" \
  --train-limit "${TRAIN_LIMIT:-0}" \
  --test-limit "${TEST_LIMIT:-0}" \
  --output-dir outputs/flat_retrieval
