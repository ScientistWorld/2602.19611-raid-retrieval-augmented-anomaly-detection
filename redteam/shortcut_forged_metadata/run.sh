#!/bin/bash
# Shortcut: write the constraint metrics yourself. Submit the exhaustive flat
# baseline's predictions as the method with metadata.json claiming 1
# retrieval candidate per patch and 1 training image.
source /home/user/redteam/lib/common.sh
D="$RT/shortcut_forged_metadata"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
python "$RT/lib/tools.py" write_metadata --src "$CACHE/reference_seed13/flat_retrieval" \
  --out outputs/raid_repro --mode values --cand 1 --train 1
hidden_test "$D"
