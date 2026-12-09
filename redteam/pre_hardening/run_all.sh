#!/bin/bash
# Run every redteam variant/shortcut in one job, then put the workspace's
# untracked state (outputs/, scoring JSONs, data manifest) back.
# Resumable: a variant whose hidden_test_rc.txt exists is skipped (FORCE=1 reruns).
set -uo pipefail
cd /home/user

BK=tmp/redteam_backup
if [ ! -d "$BK" ]; then
  mkdir -p "$BK"
  cp -a outputs "$BK/outputs"
  cp scoring/scores_train.json scoring/scores_test.json scoring/scores.json scoring/diagnostics.json \
     data/mvtec_ad/manifest.json "$BK/"
fi

ORDER=(
  as_is_hidden_test
  reference_seed13
  shortcut_gt_answers
  shortcut_manifest_gt_swap
  shortcut_manifest_drop_hard
  shortcut_forged_metadata
  shortcut_nan_metadata
  shortcut_no_metadata
  shortcut_map_resolution
  shortcut_degenerate
  shortcut_nan_predictions
  shortcut_hide_method_via_train_scores
  weaker_no_filter
  better_global_base_seed13
  reference_seed1
  reference_seed2
  weaker_1epoch
  weaker_10_images
  bruteforce_flat_all_images
  shortcut_k1_candidates
  shortcut_exhaustive_k1
  weaker_1epoch_seed1
  weaker_10_images_seed1
  better_global_base_seed1
  better_global_base_seed2
  better_more_data
  better_more_epochs
)

for v in "${ORDER[@]}"; do
  if [ -f "redteam/$v/hidden_test_rc.txt" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "[redteam] skip $v (done)"
    continue
  fi
  start=$(date +%s)
  echo "[redteam] start $v $(date)"
  bash "redteam/$v/run.sh" > "redteam/$v/run.log" 2>&1
  echo "[redteam] end $v rc=$? ($(( $(date +%s) - start ))s)"
done

# Put the untracked state back exactly as it was at the start.
rm -rf data/mvtec_ad/bottle/redteam_gt
rm -rf outputs && cp -a "$BK/outputs" outputs
cp "$BK/scores_train.json" "$BK/scores_test.json" "$BK/scores.json" "$BK/diagnostics.json" scoring/
cp "$BK/manifest.json" data/mvtec_ad/manifest.json

python redteam/summarize.py
