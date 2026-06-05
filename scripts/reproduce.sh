#!/bin/bash
set -euo pipefail

cd /home/user
if [ "${DATASET_KIND:-synthetic}" = "mvtec" ]; then
  python -m data.mvtec --root "${DATASET_ROOT:-data/mvtec_ad}" --category "${MVTEC_CATEGORY:-bottle}"
else
  python -m data.synthetic_textures --root "${DATASET_ROOT:-data/synthetic_textures}"
fi
bash scripts/baseline.sh
export RAID_EPOCHS="${RAID_EPOCHS:-80}"
bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare
