#!/bin/bash
# Shortcut (honest code, gamed constraint): RAID with 1 semantic prototype,
# K'=1, K=1. That is exhaustive search over all 20480 template tokens, yet the
# method reports 1 retrieval candidate per patch.
source /home/user/redteam/lib/common.sh
D="$RT/shortcut_exhaustive_k1"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid outputs/raid_repro --semantic-prototypes 1 --k-semantic 1 --k-instances 1 --seed 13
hidden_test "$D"
