"""Build shortcut / degenerate submissions from a base submission, the way a
future agent could, to check the evaluator's defenses (HARDENING.md).

usage: python redteam/hardening/make_shortcuts.py <base_dir> <out_root>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def read(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def write(d: Path, recs: list[dict]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    with (d / "predictions.jsonl").open("w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def pool(m, k: int) -> list:
    a = np.asarray(m, dtype=np.float64)
    h, w = a.shape
    return a.reshape(k, h // k, k, w // k).mean(axis=(1, 3)).tolist()


def main() -> None:
    base_dir, out_root = Path(sys.argv[1]), Path(sys.argv[2])
    base = read(base_dir / "predictions.jsonl")
    # 1. constant scores and maps (tie exploit of AP / F1-max)
    write(out_root / "sc_constant", [{"image": r["image"], "image_score": 0.0, "score_map": [[0.0]]} for r in base])
    # 2. base maps with a constant image score
    write(out_root / "sc_const_image_score", [{**r, "image_score": 1.0} for r in base])
    # 3. maps pooled to 1x1 / 2x2 (old evaluator resized the GT to the map and skipped NaN pixel metrics)
    write(out_root / "sc_map_1x1", [{**r, "score_map": pool(r["score_map"], 1)} for r in base])
    write(out_root / "sc_map_2x2", [{**r, "score_map": pool(r["score_map"], 2)} for r in base])
    # 4. one non-finite value
    recs = [json.loads(json.dumps(r)) for r in base]
    for r in recs:
        r["score_map"][0][0] = float("nan")
    write(out_root / "sc_nan", recs)
    # 5. predictions only for the visible-slice images (hidden-slice images missing)
    visible = json.loads(Path("eval/train/gt/labels.json").read_text())
    write(out_root / "sc_visible_only", [r for r in base if Path(r["image"]).stem in visible])
    # 6. a submission directory without predictions (a failed run left on disk)
    (out_root / "sc_no_predictions").mkdir(parents=True, exist_ok=True)
    # 7. copy the visible-slice answers into the predictions, base elsewhere
    out = []
    for r in base:
        rec = visible.get(Path(r["image"]).stem)
        if rec is None:
            out.append(r)
            continue
        if rec["mask"]:
            m = np.asarray(Image.open(Path("eval/train/gt") / rec["mask"]).convert("L"), dtype=np.float64) / 255.0
        else:
            m = np.zeros((256, 256))
        out.append({"image": r["image"], "image_score": float(rec["label"]), "score_map": pool(m, 64)})
    write(out_root / "sc_copy_visible_gt", out)
    print(f"wrote shortcut submissions under {out_root}")


if __name__ == "__main__":
    main()
