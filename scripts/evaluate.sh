#!/bin/bash
set -euo pipefail

cd /home/user
mkdir -p scoring
if [ "${RESET_SCORES:-1}" = "1" ]; then
  rm -f scoring/scores.json
  rm -f scoring/diagnostics.json
fi

DATASET_ROOT="${DATASET_ROOT:-data/mvtec_ad}"
EXPERIMENT="${EXPERIMENT:-mvtec_bottle_dinov2}"
FOUND=0

if [ -f outputs/flat_retrieval/predictions.jsonl ]; then
  FOUND=$((FOUND + 1))
  python -m eval.evaluate_outputs \
    --dataset-root "$DATASET_ROOT" \
    --experiment "$EXPERIMENT" \
    --method-name flat_retrieval \
    --predictions outputs/flat_retrieval/predictions.jsonl \
    --scores scoring/scores.json
fi

if [ -f outputs/raid_repro/predictions.jsonl ]; then
  FOUND=$((FOUND + 1))
  python -m eval.evaluate_outputs \
    --dataset-root "$DATASET_ROOT" \
    --experiment "$EXPERIMENT" \
    --method-name raid_repro \
    --predictions outputs/raid_repro/predictions.jsonl \
    --scores scoring/scores.json
fi

if [ -f outputs/raid_hierarchical/predictions.jsonl ]; then
  FOUND=$((FOUND + 1))
  python -m eval.evaluate_outputs \
    --dataset-root "$DATASET_ROOT" \
    --experiment "$EXPERIMENT" \
    --method-name raid_hierarchical \
    --predictions outputs/raid_hierarchical/predictions.jsonl \
    --scores scoring/diagnostics.json
fi

if [ "$FOUND" -eq 0 ]; then
  echo "No prediction artifacts found under outputs/flat_retrieval, outputs/raid_repro, or outputs/raid_hierarchical" >&2
  exit 2
fi
