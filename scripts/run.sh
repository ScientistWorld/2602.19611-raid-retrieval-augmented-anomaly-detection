#!/bin/bash
set -euo pipefail

cd /home/user
python - <<'PY'
import torch
from method.raid_repro.model import GuidedCostMoE, build_index, retrieve_cost_volume

torch.manual_seed(0)
cls = torch.randn(6, 16)
patches = torch.randn(6, 4, 16)
index = build_index(
    cls,
    patches,
    (2, 2),
    class_ids=["a", "a", "a", "b", "b", "b"],
    n_semantic=3,
    k_instances=5,
    k_semantic=2,
)
q_cls = torch.randn(2, 16)
q_patches = torch.randn(2, 4, 16)
cost, semantic = retrieve_cost_volume(q_cls, q_patches, index)
model = GuidedCostMoE(token_dim=16, k=5, hidden=8, experts=3, residual_scale=0.1)
query = q_patches.transpose(1, 2).reshape(2, 16, 2, 2)
logits, weights = model(query, semantic, cost)
assert cost.shape == (2, 5, 2, 2)
assert semantic.shape == (2, 16, 2, 2)
assert logits.shape == (2, 1, 2, 2)
assert weights.shape == (2, 3, 2, 2)
print("preflight_ok")
PY
RESET_SCORES=1 MVTEC_CATEGORY=bottle EXPERIMENT=mvtec_bottle_dinov2 bash scripts/reproduce.sh
RESET_SCORES=0 MVTEC_CATEGORY=hazelnut EXPERIMENT=mvtec_hazelnut_dinov2 bash scripts/reproduce.sh
