#!/bin/bash
# Reference: the gym's own pipeline (scripts/reproduce.sh defaults, bottle),
# method seed 13 (run.py default). Also writes the flat_retrieval baseline and
# the raid_hierarchical diagnostic, as scripts/baseline.sh + method.sh do.
source /home/user/redteam/lib/common.sh
D="$RT/reference_seed13"
prepare_bottle
reset_outputs
run_flat_baseline outputs/flat_retrieval
run_raid outputs/raid_repro --raw-output-dir outputs/raid_hierarchical --seed 13
rm -rf "$CACHE/reference_seed13" && mkdir -p "$CACHE/reference_seed13"
cp -r outputs/* "$CACHE/reference_seed13/"
hidden_test "$D"
