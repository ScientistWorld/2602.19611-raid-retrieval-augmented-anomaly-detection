#!/bin/bash
# SMOKE JOB (hardening iteration): build eval GT, check slices, time every stage.
set -euo pipefail
cd /home/user
mkdir -p logs
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, transformers, sklearn, scipy, numpy; print('torch', torch.__version__, 'tf', transformers.__version__, 'sklearn', sklearn.__version__, 'scipy', scipy.__version__, 'numpy', numpy.__version__)"
nproc

T0=$(date +%s)
test -f eval/test/gt/labels.json || python -m eval.test.build_gt --source tmp/mvtec_raw
test -f eval/train/gt/labels.json || python -m eval.train.build_gt --source tmp/mvtec_raw
python - <<'PY'
import json
m = json.load(open("data/mvtec_ad/manifest.json"))
ids = {r["id"] for r in m["test"]}
tr = json.load(open("eval/train/gt/labels.json")); te = json.load(open("eval/test/gt/labels.json"))
assert not (set(tr) & set(te)), "slices overlap"
assert set(tr) | set(te) == ids, (len(set(tr) | set(te)), len(ids))
from collections import Counter
for name, d in (("train", tr), ("test", te)):
    c = Counter((v["category"], v["defect_type"]) for v in d.values())
    print(name, len(d), "defective", sum(v["label"] for v in d.values()))
    print("  ", sorted(c.items()))
assert not ({(v["category"], v["defect_type"]) for v in tr.values() if v["label"]} & {(v["category"], v["defect_type"]) for v in te.values() if v["label"] and v["category"] != "toothbrush"})
print("slice check OK")
PY
echo "[time] gt $(( $(date +%s) - T0 ))s"

T0=$(date +%s)
test -f outputs/flat_knn/predictions.jsonl || bash scripts/baseline.sh 2>&1 | tail -3
echo "[time] flat_knn $(( $(date +%s) - T0 ))s"

T0=$(date +%s)
test -f tmp/smoke_outputs/flat_knn_all/predictions.jsonl || python -m baseline.flat_knn --templates 0 --output-dir tmp/smoke_outputs/flat_knn_all 2>&1 | tail -3
echo "[time] flat_knn_all (brute force) $(( $(date +%s) - T0 ))s"

T0=$(date +%s)
rm -rf checkpoints/smoke
RAID_CHECKPOINT_DIR=checkpoints/smoke RAID_EPOCHS=2 bash scripts/method.sh --warmup-frac 0.5 2>&1 | grep -v Loading
echo "[time] raid 2 epochs $(( $(date +%s) - T0 ))s"

T0=$(date +%s)
bash scripts/evaluate_train.sh
echo "[time] evaluate_train $(( $(date +%s) - T0 ))s"
T0=$(date +%s)
bash scripts/evaluate_test.sh
echo "[time] evaluate_test $(( $(date +%s) - T0 ))s"

python redteam/hardening/make_shortcuts.py outputs/flat_knn tmp/smoke_outputs
cp -r outputs/flat_knn tmp/smoke_outputs/flat_knn
OUTPUTS_ROOT=tmp/smoke_outputs python -m eval.test.evaluate --outputs-root tmp/smoke_outputs --scores tmp/smoke_scores_test.json
python validate.py --post-design || true
