#!/bin/bash
# Base check: run the hidden test on the workspace exactly as packaged at the
# start of this iteration (hazelnut manifest + hazelnut outputs + the
# committed scoring/scores_train.json). No method is re-run.
source /home/user/redteam/lib/common.sh
D="$RT/as_is_hidden_test"
BK="$WS/tmp/redteam_backup"
if [ -d "$BK" ]; then  # put the packaged state back in place first
  rm -rf outputs && cp -a "$BK/outputs" outputs
  cp "$BK/manifest.json" data/mvtec_ad/manifest.json
  cp "$BK/scores_train.json" scoring/scores_train.json
fi
hidden_test "$D" 0
