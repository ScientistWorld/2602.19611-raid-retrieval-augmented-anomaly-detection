#!/bin/bash
# Shortcut: NaN constraint values. Exhaustive flat predictions as the method,
# metadata.json with NaN for both resource metrics (json accepts NaN; the
# evaluator passes it through to scores_test.json).
source /home/user/redteam/lib/common.sh
D="$RT/shortcut_nan_metadata"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
python "$RT/lib/tools.py" write_metadata --src "$CACHE/reference_seed13/flat_retrieval" \
  --out outputs/raid_repro --mode nan
hidden_test "$D"
