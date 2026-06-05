#!/bin/bash
set -euo pipefail

cd /home/user
python -m baseline.flat_retrieval \
  --dataset-root data/synthetic_textures \
  --output-dir outputs/flat_retrieval
