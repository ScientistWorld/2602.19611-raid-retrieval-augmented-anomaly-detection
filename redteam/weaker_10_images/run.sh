#!/bin/bash
# Weaker variant (less data): reference config with 10 template images
# instead of 80. Also probes the train_images bonus.
source /home/user/redteam/lib/common.sh
D="$RT/weaker_10_images"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid outputs/raid_repro --train-limit 10 --seed 13
hidden_test "$D"
