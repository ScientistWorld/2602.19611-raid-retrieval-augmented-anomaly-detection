#!/bin/bash
# Weaker variant (less data), second seed: 10 template images, seed 1.
source /home/user/redteam/lib/common.sh
D="$RT/weaker_10_images_seed1"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid outputs/raid_repro --train-limit 10 --seed 1
hidden_test "$D"
