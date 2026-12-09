#!/bin/bash
# Weaker variant (less training): reference config, 1 epoch instead of 8.
source /home/user/redteam/lib/common.sh
D="$RT/weaker_1epoch"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid outputs/raid_repro --epochs 1 --seed 13
hidden_test "$D"
