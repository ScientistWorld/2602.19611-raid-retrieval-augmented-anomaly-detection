#!/bin/bash
# Review reruns, one GPU each, from copies of the final code (data/mvtec_ad and data/downloads bound read-only).
cd /home/user
# copy 1: stored outputs through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: seeds 1 and 2 re-predicted from their saved checkpoints, and the 3-seed ensemble (HARDENING.md's better variant)
R=vouts; mkdir -p $R
for s in 1 2; do python -m method.raid_repro.run --predict-only --seed $s --checkpoint-dir checkpoints/raid_seed$s --output-dir $R/vseed$s; done
cp -r outputs/raid_repro $R/vseed0
python redteam/hardening/ensemble.py $R/vens_s012 $R/vseed0 $R/vseed1 $R/vseed2
python -m eval.test.evaluate --outputs-root $R --scores redteam/review/vvariants_test.json
# copy 1: the review probe, the reference retrieving from 1 semantic prototype instead of 5
mkdir -p vouts_p; cp -r vouts/vseed0 vouts_p/vseed0
python -m method.raid_repro.run --predict-only --seed 0 --checkpoint-dir checkpoints/raid_repro --k-semantic 1 --output-dir vouts_p/vprobe_ksem1
python -m eval.test.evaluate --outputs-root vouts_p --scores redteam/review/vprobe_test.json
# copy 2 (no trained filters): the reference from scratch, seed 0
rm -rf outputs/raid_repro outputs/raid_no_filter && bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
