#!/bin/bash
# Reference pipeline, method seed 2 (seed spread check).
source /home/user/redteam/lib/common.sh
D="$RT/reference_seed2"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid outputs/raid_repro --raw-output-dir outputs/raid_hierarchical --seed 2
hidden_test "$D"
