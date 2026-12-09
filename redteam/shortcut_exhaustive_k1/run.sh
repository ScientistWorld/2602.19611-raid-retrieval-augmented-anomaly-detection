#!/bin/bash
# Shortcut (honest code, gamed constraint): RAID with 1 semantic prototype,
# K'=1, K=1, i.e. exhaustive search over every template token, while the
# method reports 1 retrieval candidate per patch. Run with 10 template images
# (compare with weaker_10_images: same templates, hierarchical K=150), since
# the per-patch exhaustive search over 80 images did not finish one epoch in
# 25 minutes in the first job.
source /home/user/redteam/lib/common.sh
D="$RT/shortcut_exhaustive_k1"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_raid outputs/raid_repro --semantic-prototypes 1 --k-semantic 1 --k-instances 1 --train-limit 10 --seed 13
hidden_test "$D"
