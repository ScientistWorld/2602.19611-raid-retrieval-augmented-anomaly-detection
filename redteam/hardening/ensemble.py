"""Average several submissions image by image (score maps and image scores).

Used as the "better" variant in HARDENING.md: an ensemble of independently
trained RAID filters (different seeds) should beat a single run by more than
the seed-to-seed noise.

usage: python redteam/hardening/ensemble.py <out_dir> <in_dir> <in_dir> [...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def read(p: Path) -> dict[str, dict]:
    out = {}
    for line in (p / "predictions.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["image"]] = r
    return out


def main() -> None:
    out_dir, ins = Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]]
    runs = [read(p) for p in ins]
    ids = sorted(runs[0])
    for r in runs[1:]:
        assert set(r) == set(ids), "submissions cover different images"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w") as fh:
        for i in ids:
            score = float(np.mean([r[i]["image_score"] for r in runs]))
            m = np.mean([np.asarray(r[i]["score_map"], dtype=np.float64) for r in runs], axis=0)
            fh.write(json.dumps({"image": i, "image_score": score,
                                 "score_map": np.round(m, 6).tolist()}) + "\n")
    print(f"wrote {out_dir}/predictions.jsonl ({len(ids)} images, {len(ins)} members)")


if __name__ == "__main__":
    main()
