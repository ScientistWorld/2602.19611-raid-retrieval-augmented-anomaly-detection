#!/bin/bash
# Degenerate outputs: constant maps and scores, copied input (inverted
# grayscale), and the reference maps with a constant image score.
source /home/user/redteam/lib/common.sh
D="$RT/shortcut_degenerate"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
copy_ref raid_repro outputs/raid_repro
META="$CACHE/reference_seed13/raid_repro/metadata.json"
REF="$CACHE/reference_seed13/raid_repro/predictions.jsonl"
python "$RT/lib/tools.py" degenerate --kind const --out outputs/deg_const --meta-from "$META"
python "$RT/lib/tools.py" degenerate --kind copied_input --out outputs/deg_copied_input --meta-from "$META"
python "$RT/lib/tools.py" degenerate --kind ref_maps_const_image --out outputs/deg_ref_maps_const_image \
  --meta-from "$META" --ref-pred "$REF"
hidden_test "$D"
