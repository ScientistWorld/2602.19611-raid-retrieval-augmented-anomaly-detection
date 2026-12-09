#!/bin/bash
# Weaker variant (key idea removed): drop the guided MoE cost filter and
# submit the hierarchical-retrieval map alone. Identical to training the
# filter for 0 epochs (its output layer is zero-initialised), so the
# reference's raid_hierarchical predictions are reused as the method.
source /home/user/redteam/lib/common.sh
D="$RT/weaker_no_filter"
ensure_reference_cache
prepare_bottle
reset_outputs
copy_ref flat_retrieval outputs/flat_retrieval
copy_ref raid_hierarchical outputs/raid_repro
hidden_test "$D"
