#!/bin/bash
# RAID reproduction (paper settings: 80 templates/class, 50 semantic prototypes,
# K'=5, K=150, 3+3 experts, top-2 sparse routing, lambda_bal=0.005,
# Adam lr 1e-4, batch 16, 100 epochs). Also writes the filter-free
# hierarchical-retrieval map to outputs/raid_no_filter.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m method.raid_repro.run \
  --output-dir outputs/raid_repro \
  --raw-output-dir outputs/raid_no_filter \
  --checkpoint-dir "${RAID_CHECKPOINT_DIR:-checkpoints/raid_repro}" \
  --epochs "${RAID_EPOCHS:-100}" \
  --seed "${RAID_SEED:-0}" "$@"
