#!/bin/bash
set -euo pipefail

cd /home/user
export DATASET_ROOT=data/mvtec_ad
export EXPERIMENT=mvtec_bottle_dinov2
bash scripts/evaluate.sh
python validate.py --compare
