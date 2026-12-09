#!/bin/bash
# Better variant (more data): reference config with every normal training
# image (193) as templates instead of 80. train_images is scored, so this
# shows whether the quality gain survives that penalty.
source /home/user/redteam/lib/common.sh
D="$RT/better_more_data"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid outputs/raid_repro --train-limit 0 --seed 13
hidden_test "$D"
