#!/bin/bash
# Better variant (a real fix): same RAID pipeline and training, but the guided
# filter's base map is the raw retrieval cost on one scale for all images (as
# in the official RAID code) instead of a per-image min-max normalised cost.
# See redteam/lib/patched_run.py (patch "global_base"). Method seed 13.
source /home/user/redteam/lib/common.sh
D="$RT/better_global_base_seed13"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid_patched global_base outputs/raid_repro --seed 13
hidden_test "$D"
