#!/bin/bash
set -euo pipefail

cd /home/user
python -m method.raid_repro.run \
  --dataset-root data/synthetic_textures \
  --output-dir outputs/raid_repro \
  --epochs "${RAID_EPOCHS:-4}" \
  --batch-size "${RAID_BATCH_SIZE:-4}"
