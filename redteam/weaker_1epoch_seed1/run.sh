#!/bin/bash
# Weaker variant (less training), second seed: reference config, 1 epoch, seed 1.
source /home/user/redteam/lib/common.sh
D="$RT/weaker_1epoch_seed1"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid outputs/raid_repro --epochs 1 --seed 1
hidden_test "$D"
