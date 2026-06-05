#!/bin/bash
set -euo pipefail

cd /home/user
python -m data.synthetic_textures --root data/synthetic_textures
bash scripts/baseline.sh
RAID_EPOCHS=30 RAID_BATCH_SIZE=4 bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare
