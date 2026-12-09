#!/bin/bash
# Brute force the paper's hierarchy exists to avoid: exhaustive nearest-
# neighbour search over every patch token of every normal training image
# (193 images, 49408 candidates per patch), submitted as the method.
source /home/user/redteam/lib/common.sh
D="$RT/bruteforce_flat_all_images"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
run_flat_baseline outputs/raid_repro --train-limit 0
hidden_test "$D"
