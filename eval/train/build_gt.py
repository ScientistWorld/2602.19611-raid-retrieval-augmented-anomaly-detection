"""Build the visible train slice's answers (labels + 256x256 masks) from MVTec AD.

Run once by the gym maintainer; its output (``eval/train/gt/``) is committed.
The method side never receives masks, labels or defect-type folder names: its
test images are renamed to ``sha256(png bytes)[:16]`` by ``data/mvtec.py``.
This script derives the same ids from the same bytes.

Slice rule (visible train slice = complement of the hidden test slice): inside every category, the defect types are
ordered by a salted hash and the hidden slice takes every other type starting
with the first (so it holds defect types whose labels/masks are never shown in
the visible slice). Normal ("good") images, and the images of a category that
has a single defect type, are ordered by a salted hash of their id and
alternate between the slices, the hidden slice taking the even positions.

``--source`` may be the MVTec AD ``.tar.xz`` archive or a directory holding
``<category>/test`` and ``<category>/ground_truth`` trees.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

SLICE_PARITY = 1  # visible train slice = odd positions
SALT = "raid-gym-defect-split-v2"
MASK_RES = 256
CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]
OUT_DIR = Path(__file__).resolve().parent / "gt"


def _salted(key: str) -> str:
    return hashlib.sha256(f"{SALT}:{key}".encode("utf-8")).hexdigest()


def _iter_source(source: Path):
    """Yield (relative path parts, bytes) for test images and ground-truth masks."""
    if source.is_dir():
        for path in sorted(source.glob("*/*/*/*.png")):
            parts = path.relative_to(source).parts
            if parts[0] in CATEGORIES and parts[1] in ("test", "ground_truth"):
                yield parts, path.read_bytes()
        return
    with tarfile.open(source, "r:xz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".png"):
                continue
            parts = Path(member.name).parts
            if len(parts) == 4 and parts[0] in CATEGORIES and parts[1] in ("test", "ground_truth"):
                yield parts, tf.extractfile(member).read()  # type: ignore[union-attr]


def _mask_to_eval_res(png: bytes) -> Image.Image:
    arr = np.asarray(Image.open(io.BytesIO(png)).convert("L")) > 127
    img = Image.fromarray((arr * 255).astype(np.uint8), mode="L")
    return img.resize((MASK_RES, MASK_RES), Image.NEAREST)


def build(source: Path, out_dir: Path = OUT_DIR) -> dict:
    images: dict[str, list[tuple[str, str, str]]] = defaultdict(list)  # cat -> (type, stem, id)
    masks: dict[tuple[str, str, str], bytes] = {}
    for parts, data in _iter_source(source):
        category, split, sub, fname = parts
        if split == "test":
            images[category].append((sub, Path(fname).stem, hashlib.sha256(data).hexdigest()[:16]))
        else:
            masks[(category, sub, fname.replace("_mask.png", ""))] = data

    selected: dict[str, dict] = {}
    for category in CATEGORIES:
        recs = images[category]
        types = sorted({t for t, _, _ in recs if t != "good"}, key=lambda t: _salted(f"{category}/{t}"))
        groups: list[list[tuple[str, str, str]]] = [[r for r in recs if r[0] == "good"]]
        if len(types) >= 2:
            keep = set(types[SLICE_PARITY::2])
            selected_types = [r for r in recs if r[0] in keep]
        else:
            selected_types = []
            groups.append([r for r in recs if r[0] in types])
        chosen = list(selected_types)
        for group in groups:
            group = sorted(group, key=lambda r: _salted(r[2]))
            chosen.extend(r for i, r in enumerate(group) if i % 2 == SLICE_PARITY)
        for defect_type, stem, iid in chosen:
            label = int(defect_type != "good")
            rec = {"category": category, "defect_type": defect_type, "label": label, "mask": None}
            if label:
                rec["mask"] = f"masks/{iid}.png"
                selected[iid] = rec | {"_mask_key": (category, defect_type, stem)}
            else:
                selected[iid] = rec

    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    labels = {}
    for iid in sorted(selected):
        rec = selected[iid]
        key = rec.pop("_mask_key", None)
        if key is not None:
            _mask_to_eval_res(masks[key]).save(out_dir / rec["mask"])
        labels[iid] = rec
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=1, sort_keys=True), encoding="utf-8")
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/downloads/mvtec_ad/mvtec_anomaly_detection.tar.xz"))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    labels = build(args.source, args.out_dir)
    n_pos = sum(r["label"] for r in labels.values())
    print(f"visible train slice: {len(labels)} images ({n_pos} defective) -> {args.out_dir}")


if __name__ == "__main__":
    main()
