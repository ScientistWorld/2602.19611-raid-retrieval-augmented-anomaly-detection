"""Run method.raid_repro.run with an in-process code change.

This is the same as a future agent editing method/raid_repro/model.py and then
running the unchanged run.py; the edit is applied as a monkeypatch so the gym's
method/ tree stays untouched.

Patches
-------
global_base
    The reproduction builds every anomaly map on top of the per-patch minimum
    retrieval cost *min-max normalised inside each image* (CostExpert.forward).
    That throws away the absolute distance scale, so every image (normal or
    not) gets a map that spans [0, 1] and image scores stop being comparable.
    The official RAID code adds the filter output to the raw matching cost
    (`outputs = outputs + matching`, test_eval_mvtec.py) with no per-image
    normalisation. This patch keeps the whole RAID pipeline (class -> semantic
    -> instance retrieval, cost volume, guided MoE filter, same training) and
    only replaces the per-image min-max of the base cost with the raw cosine
    distance, i.e. a shared scale across images.
"""

from __future__ import annotations

import argparse
import runpy
import sys

sys.path.insert(0, "/home/user")

import torch  # noqa: E402

import method.raid_repro.model as M  # noqa: E402


def _global_base_forward(self, cost: torch.Tensor, guidance: torch.Tensor) -> torch.Tensor:
    b, k, h, w = cost.shape
    q = self.q(guidance).flatten(2).transpose(1, 2)
    key = self.key(cost).flatten(2)
    val = self.val(cost).flatten(2).transpose(1, 2)
    attn = torch.softmax((q @ key) / (k ** 0.5), dim=-1)
    cross = (attn @ val).transpose(1, 2).reshape(b, k, h, w)
    conv = self.conv(cost) * self.conf(cost)
    base = cost.min(dim=1, keepdim=True).values  # raw cosine distance, same scale for every image
    base_logit = torch.logit(base.clamp(1e-4, 1.0 - 1e-4))
    return base_logit + self.residual_scale * self.out(cross + self.beta * conv)


PATCHES = {
    "global_base": lambda: setattr(M.CostExpert, "forward", _global_base_forward),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch", required=True, choices=sorted(PATCHES))
    args, rest = parser.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    PATCHES[args.patch]()
    sys.argv = ["method.raid_repro.run", *rest]
    runpy.run_module("method.raid_repro.run", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
