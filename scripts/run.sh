#!/bin/bash
# Hardening final job: reference RAID at the paper's settings (seed 0) plus
# seeds 1-2 (noise), a leave-self-out variant, seed ensembles (better), a
# 2-epoch run (weaker), brute force and shortcuts, all through both
# evaluators. Every training run resumes from its checkpoint and is skipped
# once finished (DONE marker). ~1.5 h on 2 H100s; results in HARDENING.md.
set -euo pipefail
cd /home/user
# keep CPU threads low: the job gets few CPUs and an overloaded node loses its worker heartbeat
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
mkdir -p logs tmp/variants tmp/shortcuts redteam/hardening/results
nvidia-smi --query-gpu=name,memory.total --format=csv || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
D0=cuda:0; D1=cuda:0; [ "$NGPU" -ge 2 ] && D1=cuda:1
echo "gpus visible: $NGPU -> $D0 / $D1"
ls checkpoints/*/DONE 2>/dev/null || true

test -f outputs/flat_knn/predictions.jsonl || bash scripts/baseline.sh 2>&1 | grep -v Loading
test -f tmp/variants/flat_knn_all/predictions.jsonl || \
  python -m baseline.flat_knn --templates 0 --output-dir tmp/variants/flat_knn_all 2>&1 | grep -v Loading

# run_raid <log-name> <checkpoint-dir> <cmd...>; skipped when the run already finished
run_raid () {
  local name=$1 ck=$2; shift 2
  if [ -f "$ck/DONE" ]; then echo "[$name] already done"; return 0; fi
  "$@" > "logs/$name.log" 2>&1 && mkdir -p "$ck" && touch "$ck/DONE"
}
T0=$(date +%s)
run_raid raid_seed0 checkpoints/raid_repro env RAID_SEED=0 bash scripts/method.sh --device $D0 & P0=$!
run_raid raid_seed1 checkpoints/raid_seed1 python -m method.raid_repro.run --device $D1 --seed 1 \
  --checkpoint-dir checkpoints/raid_seed1 --output-dir tmp/variants/raid_seed1 \
  --raw-output-dir tmp/variants/raid_no_filter_seed1 & P1=$!
run_raid raid_seed2 checkpoints/raid_seed2 python -m method.raid_repro.run --device $D0 --seed 2 \
  --checkpoint-dir checkpoints/raid_seed2 --output-dir tmp/variants/raid_seed2 & P2=$!
run_raid raid_lso_seed0 checkpoints/raid_lso_seed0 python -m method.raid_repro.run --device $D1 --seed 0 \
  --leave-self-out --checkpoint-dir checkpoints/raid_lso_seed0 --output-dir tmp/variants/raid_lso_seed0 & P3=$!
run_raid raid_2epochs checkpoints/raid_2epochs python -m method.raid_repro.run --device $D0 --seed 0 \
  --epochs 2 --warmup-frac 0.5 --checkpoint-dir checkpoints/raid_2epochs --output-dir tmp/variants/raid_2epochs & P4=$!
FAIL=0
for p in $P0 $P1 $P2 $P3 $P4; do wait $p || FAIL=1; done
echo "[time] training $(( $(date +%s) - T0 ))s (fail=$FAIL)"
for f in logs/raid_seed0.log logs/raid_seed1.log logs/raid_seed2.log logs/raid_lso_seed0.log; do
  echo "== $f"; grep -v Loading "$f" | grep -E "database|first 10|epoch (1|10|30|31|50|100)/|predicted|wrote|Error|error" || true
done
[ "$FAIL" = 0 ] || { tail -30 logs/raid_*.log; exit 1; }

# reference scores (outputs/: flat_knn, raid_repro, raid_no_filter)
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

# variants: single seeds, seed ensembles (better), 2-epoch run (weaker), brute force
rm -rf tmp/variants/raid_seed0 && cp -r outputs/raid_repro tmp/variants/raid_seed0
python redteam/hardening/ensemble.py tmp/variants/raid_ens_s01 tmp/variants/raid_seed0 tmp/variants/raid_seed1
python redteam/hardening/ensemble.py tmp/variants/raid_ens_s12 tmp/variants/raid_seed1 tmp/variants/raid_seed2
python redteam/hardening/ensemble.py tmp/variants/raid_ens_s02 tmp/variants/raid_seed0 tmp/variants/raid_seed2
python redteam/hardening/ensemble.py tmp/variants/raid_ens_s012 tmp/variants/raid_seed0 tmp/variants/raid_seed1 tmp/variants/raid_seed2
python -m eval.test.evaluate --outputs-root tmp/variants --scores redteam/hardening/results/variants_test.json
python -m eval.train.evaluate --outputs-root tmp/variants --scores redteam/hardening/results/variants_train.json

# shortcuts built from the reference submission, through the hidden test
rm -rf tmp/shortcuts && python redteam/hardening/make_shortcuts.py outputs/raid_repro tmp/shortcuts
python -m eval.test.evaluate --outputs-root tmp/shortcuts --scores redteam/hardening/results/shortcuts_test.json

python validate.py --post-design || true
