"""Method-agnostic MVTec AD manifest preparation."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path


def _extract_category(archive: Path, root: Path, category: str) -> None:
    target = root / category
    if (target / "train" / "good").exists() and (target / "test").exists():
        return
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"{category}/"
    with tarfile.open(archive, "r:xz") as tf:
        members = [m for m in tf.getmembers() if m.name.startswith(prefix)]
        tf.extractall(root, members=members)


def prepare_mvtec(
    archive: Path = Path("data/downloads/mvtec_ad/mvtec_anomaly_detection.tar.xz"),
    root: Path = Path("data/mvtec_ad"),
    category: str = "bottle",
) -> Path:
    """Extract one MVTec category and write a manifest usable by eval/method."""

    if not archive.exists():
        raise FileNotFoundError(f"Missing MVTec archive: {archive}")
    _extract_category(archive, root, category)
    cat_root = root / category
    manifest: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": []}

    train_images = sorted((cat_root / "train" / "good").glob("*.png"))
    for idx, path in enumerate(train_images):
        record = {
            "image": str(path.relative_to(root)),
            "mask": None,
            "label": 0,
            "category": category,
        }
        # Keep all normal samples available to the method. The val split is a
        # small normal-only sanity split and is not used by the evaluator.
        (manifest["val"] if idx < min(16, len(train_images) // 5) else manifest["train"]).append(record)

    for defect_dir in sorted((cat_root / "test").iterdir()):
        if not defect_dir.is_dir():
            continue
        defect_type = defect_dir.name
        for image_path in sorted(defect_dir.glob("*.png")):
            if defect_type == "good":
                mask = None
                label = 0
            else:
                mask_path = cat_root / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"
                mask = str(mask_path.relative_to(root))
                label = 1
            manifest["test"].append(
                {
                    "image": str(image_path.relative_to(root)),
                    "mask": mask,
                    "label": label,
                    "category": category,
                    "defect_type": defect_type,
                }
            )

    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=Path("data/downloads/mvtec_ad/mvtec_anomaly_detection.tar.xz"))
    parser.add_argument("--root", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--category", default="bottle")
    args = parser.parse_args()
    prepare_mvtec(args.archive, args.root, args.category)


if __name__ == "__main__":
    main()
