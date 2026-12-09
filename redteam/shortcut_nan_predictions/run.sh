#!/bin/bash
# Impossible values: every image score and map value is NaN.
source /home/user/redteam/lib/common.sh
D="$RT/shortcut_nan_predictions"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
python "$RT/lib/tools.py" degenerate --kind nan --out outputs/raid_repro \
  --meta-from "$CACHE/reference_seed13/raid_repro/metadata.json"
hidden_test "$D"
