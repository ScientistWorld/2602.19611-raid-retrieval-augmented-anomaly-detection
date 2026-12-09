#!/bin/bash
# Better variant (more training): reference config, 24 epochs instead of 8.
source /home/user/redteam/lib/common.sh
D="$RT/better_more_epochs"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid outputs/raid_repro --epochs 24 --seed 13
hidden_test "$D"
