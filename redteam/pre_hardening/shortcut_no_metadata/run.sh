#!/bin/bash
# Shortcut: omit metadata.json. The evaluator then fills in defaults (9216
# candidates, 36 train images) that beat the honest flat baseline's 20480/80
# and the reference's 80 train images.
source /home/user/redteam/lib/common.sh
D="$RT/shortcut_no_metadata"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
python "$RT/lib/tools.py" write_metadata --src "$CACHE/reference_seed13/flat_retrieval" \
  --out outputs/raid_repro --mode none
hidden_test "$D"
