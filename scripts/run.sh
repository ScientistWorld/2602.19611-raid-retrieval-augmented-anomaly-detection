#!/bin/bash
set -euo pipefail

cd /home/user

# Post-hoc train/test scoring for the existing final prediction artifacts.
# The current artifact set and manifest are for the MVTec hazelnut slice.
RESET_SCORES=1 EXPERIMENT=mvtec_hazelnut_dinov2 bash scripts/evaluate_train.sh
RESET_SCORES=1 EXPERIMENT=mvtec_hazelnut_dinov2 bash scripts/evaluate_test.sh
