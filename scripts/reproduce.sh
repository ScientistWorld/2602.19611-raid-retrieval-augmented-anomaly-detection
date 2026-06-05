#!/bin/bash
set -euo pipefail

cd /home/user
python -m data.synthetic_textures --root data/synthetic_textures
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
python validate.py --compare
