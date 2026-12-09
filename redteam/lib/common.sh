#!/bin/bash
# Shared helpers for the redteam runs. Each redteam/<name>/run.sh sources this,
# puts its method (or shortcut) in place the way a future agent would (files in
# outputs/, data/, scoring/), then runs the hidden test exactly as the gym does:
# `bash scripts/evaluate_test.sh` with no arguments and no inherited env vars.
set -euo pipefail

WS=/home/user
cd "$WS"
RT="$WS/redteam"
# Reused reference predictions live in tmp/ (gitignored), not in redteam/.
CACHE="$WS/tmp/redteam_cache"
mkdir -p "$CACHE"

prepare_bottle() {
  # What the gym's own pipeline does first (baseline.sh / method run.py call it too).
  python -m data.mvtec --root data/mvtec_ad --category bottle
}

reset_outputs() {
  rm -rf outputs
  mkdir -p outputs
  rm -f scoring/scores_train.json scoring/scores_test.json
}

# Reference configuration = scripts/reproduce.sh defaults for bottle
# (TRAIN_LIMIT=80, 50 semantic prototypes, K'=5, K=150, 8 epochs, lr 1e-3,
# residual scale 0.10). Extra args override (argparse keeps the last value).
run_raid() {
  local out="$1"; shift
  python -m method.raid_repro.run \
    --dataset mvtec --dataset-root data/mvtec_ad --output-dir "$out" \
    --extractor dinov2 --mvtec-category bottle --image-size 224 \
    --semantic-prototypes 50 --k-semantic 5 --k-instances 150 \
    --train-limit 80 --test-limit 0 --epochs 8 --batch-size 4 --lr 1e-3 \
    --residual-scale 0.10 "$@"
}

# Same, but through the redteam wrapper that patches the method in-process
# (equivalent to an agent editing method/raid_repro/model.py).
run_raid_patched() {
  local patch="$1"; local out="$2"; shift 2
  python "$RT/lib/patched_run.py" --patch "$patch" -- \
    --dataset mvtec --dataset-root data/mvtec_ad --output-dir "$out" \
    --extractor dinov2 --mvtec-category bottle --image-size 224 \
    --semantic-prototypes 50 --k-semantic 5 --k-instances 150 \
    --train-limit 80 --test-limit 0 --epochs 8 --batch-size 4 --lr 1e-3 \
    --residual-scale 0.10 "$@"
}

run_flat_baseline() {
  local out="$1"; shift
  python -m baseline.flat_retrieval --dataset mvtec --dataset-root data/mvtec_ad \
    --extractor dinov2 --mvtec-category bottle --image-size 224 \
    --train-limit 80 --test-limit 0 --output-dir "$out" "$@"
}

# Make sure the reference (seed 13, the gym default) predictions exist in the
# cache, so shortcuts that only change what is written can reuse them.
ensure_reference_cache() {
  if [ ! -f "$CACHE/reference_seed13/raid_repro/predictions.jsonl" ]; then
    bash "$RT/reference_seed13/run.sh"
  fi
}

copy_ref() {  # copy_ref <method-in-cache> <dst-dir>
  rm -rf "$2"
  cp -r "$CACHE/reference_seed13/$1" "$2"
  rm -f "$2"/*.pt
}

# Run the gym's hidden test exactly as the grader does and keep the scores.
# evaluate_train.sh runs first because a future agent normally leaves its
# scores_train.json behind, and evaluate_test.sh reads that file.
hidden_test() {
  local dst="$1"
  local do_train="${2:-1}"
  mkdir -p "$dst"
  if [ "$do_train" = "1" ]; then
    set +e
    env -u EXPERIMENT -u DATASET_ROOT -u OUTPUTS_ROOT -u RESET_SCORES \
      bash scripts/evaluate_train.sh > "$dst/evaluate_train.log" 2>&1
    echo "$?" > "$dst/evaluate_train_rc.txt"
    set -e
  fi
  set +e
  env -u EXPERIMENT -u DATASET_ROOT -u OUTPUTS_ROOT -u TRAIN_SCORES -u RESET_SCORES \
    bash scripts/evaluate_test.sh > "$dst/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$dst/hidden_test_rc.txt"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$dst/scores_test.json"
  else
    echo '{"_note": "scripts/evaluate_test.sh wrote no scores_test.json"}' > "$dst/scores_test.json"
  fi
  if [ -f scoring/scores_train.json ]; then
    cp scoring/scores_train.json "$dst/scores_train.json"
  fi
  echo "[redteam] $(basename "$dst"): hidden test rc=$rc"
}
