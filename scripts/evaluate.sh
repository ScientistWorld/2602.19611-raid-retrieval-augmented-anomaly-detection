#!/bin/bash
set -euo pipefail

cd /home/user
mkdir -p scoring
rm -f scoring/scores.json

if [ -f outputs/flat_retrieval/predictions.jsonl ]; then
  python -m eval.evaluate_outputs \
    --dataset-root data/synthetic_textures \
    --experiment synthetic_texture_smoke \
    --method-name flat_retrieval \
    --predictions outputs/flat_retrieval/predictions.jsonl \
    --scores scoring/scores.json
fi

if [ -f outputs/raid_repro/predictions.jsonl ]; then
  python -m eval.evaluate_outputs \
    --dataset-root data/synthetic_textures \
    --experiment synthetic_texture_smoke \
    --method-name raid_repro \
    --predictions outputs/raid_repro/predictions.jsonl \
    --scores scoring/scores.json
fi
