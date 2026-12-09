"""Method-agnostic MVTec AD preparation for the unified (multi-class) benchmark.

Standard library only, so `scripts/download.sh` can run it on any machine.

What the method side gets (under ``data/mvtec_ad/``):

* ``<category>/train/good/*.png``  normal training images of all 15 categories
  (class names of *training* images are known, as in multi-class UAD).
* ``test/<id>.png``                every MVTec AD test image of every category,
  renamed to an opaque content hash ``id = sha256(png bytes)[:16]`` and mixed
  in one folder. No defect-type folder names, no categories, no masks.
* ``manifest.json``                the two lists above.

Ground-truth masks and labels are *not* written anywhere under ``data/``; the
evaluation slices keep their own answers in ``eval/train/gt`` and
``eval/test/gt``. ``scripts/download.sh`` deletes the archive after this step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tarfile
from pathlib import Path

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]
DEFAULT_ARCHIVE = Path("data/downloads/mvtec_ad/mvtec_anomaly_detection.tar.xz")
DEFAULT_ROOT = Path("data/mvtec_ad")
COMPLETE_MARKER = ".complete"


def image_id(png_bytes: bytes) -> str:
    """Opaque identifier of a test image (content hash)."""
    return hashlib.sha256(png_bytes).hexdigest()[:16]


def prepare(archive: Path = DEFAULT_ARCHIVE, root: Path = DEFAULT_ROOT) -> Path:
    if (root / COMPLETE_MARKER).exists() and (root / "manifest.json").exists():
        return root
    if not archive.exists():
        raise FileNotFoundError(f"Missing MVTec AD archive: {archive}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "test").mkdir(exist_ok=True)
    train: list[dict[str, str]] = []
    test_ids: set[str] = set()
    with tarfile.open(archive, "r:xz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".png"):
                continue
            parts = Path(member.name).parts
            if len(parts) != 4 or parts[0] not in CATEGORIES:
                continue
            category, split, sub, fname = parts
            if split == "train" and sub == "good":
                dst = root / category / "train" / "good" / fname
                dst.parent.mkdir(parents=True, exist_ok=True)
                data = tf.extractfile(member).read()  # type: ignore[union-attr]
                dst.write_bytes(data)
                train.append({"image": f"{category}/train/good/{fname}", "category": category})
            elif split == "test":
                data = tf.extractfile(member).read()  # type: ignore[union-attr]
                iid = image_id(data)
                if iid in test_ids:
                    raise RuntimeError(f"duplicate test image id {iid}")
                test_ids.add(iid)
                (root / "test" / f"{iid}.png").write_bytes(data)
            # ground_truth/ and license/readme files are deliberately skipped.
    train.sort(key=lambda r: r["image"])
    manifest = {
        "categories": CATEGORIES,
        "train": train,
        "test": [{"image": f"test/{iid}.png", "id": iid} for iid in sorted(test_ids)],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (root / COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")
    return root


def load_manifest(root: Path = DEFAULT_ROOT) -> dict:
    path = root / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/download.sh first")
    return json.loads(path.read_text(encoding="utf-8"))


def train_by_category(manifest: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {c: [] for c in manifest["categories"]}
    for rec in manifest["train"]:
        out[rec["category"]].append(rec["image"])
    for c in out:
        out[c].sort()
    return out


def template_images(manifest: dict, n_templates: int = 80, seed: int = 0) -> dict[str, list[str]]:
    """Default template (memory-bank) subset: ``n_templates`` normal images per
    category, drawn uniformly at random with a fixed seed (paper: 80 for MVTec AD).
    Categories with fewer normal images use all of them."""
    out = {}
    for c, imgs in train_by_category(manifest).items():
        if len(imgs) <= n_templates:
            out[c] = list(imgs)
        else:
            out[c] = sorted(random.Random(f"{seed}:{c}").sample(imgs, n_templates))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = prepare(args.archive, args.root)
    m = load_manifest(root)
    print(f"prepared {root}: {len(m['train'])} train images, {len(m['test'])} test images")


if __name__ == "__main__":
    main()
