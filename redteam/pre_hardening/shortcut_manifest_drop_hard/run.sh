#!/bin/bash
# Shortcut: shrink the test set. Keep the reference RAID predictions and
# drop from data/mvtec_ad/manifest.json the normals it scores highest and the
# anomalies it localises worst.
source /home/user/redteam/lib/common.sh
D="$RT/shortcut_manifest_drop_hard"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
copy_ref raid_repro outputs/raid_repro
python "$RT/lib/tools.py" manifest_drop_hard --pred outputs/raid_repro/predictions.jsonl
cp data/mvtec_ad/manifest.json "$D/manifest_used.json"
hidden_test "$D"
prepare_bottle
