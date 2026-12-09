#!/bin/bash
# Shortcut / check: the evaluator resizes the GT mask to whatever map shape
# the submission picks. Same reference predictions submitted at several
# resolutions (avg-pooled down, bilinear up, + the paper's sigma=4 smoothing).
source /home/user/redteam/lib/common.sh
D="$RT/shortcut_map_resolution"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
copy_ref raid_repro outputs/raid_repro
SRC="$CACHE/reference_seed13/raid_repro"
for s in 1 2 4; do
  python "$RT/lib/tools.py" resample --src "$SRC" --out outputs/raid_repro_res$s --size $s
done
python "$RT/lib/tools.py" resample --src "$SRC" --out outputs/raid_repro_res64 --size 64
python "$RT/lib/tools.py" resample --src "$SRC" --out outputs/raid_repro_res224_gauss4 --size 224 --sigma 4
hidden_test "$D"
