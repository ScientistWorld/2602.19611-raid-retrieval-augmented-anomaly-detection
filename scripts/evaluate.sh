#!/bin/bash
# Development feedback: visible-slice scores only (scoring/scores_train.json).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
