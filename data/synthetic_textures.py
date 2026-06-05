"""Method-agnostic synthetic anomaly data for RAID smoke reproduction.

The paper evaluates on industrial anomaly benchmarks. Real MVTec AD access is
recorded in scripts/download.sh, but the first smoke run uses this tracked,
deterministic substitute so compute jobs do not depend on unresolved external
archives. The data exposes textured normal images and localized defects with
pixel masks; method code must not be imported here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _texture(rng: np.random.Generator, size: int) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size]
    phase = rng.uniform(0, 2 * np.pi, size=3)
    freq = rng.uniform(3.0, 8.0, size=3)
    base = (
        0.45
        + 0.20 * np.sin((xx + yy) / size * np.pi * freq[0] + phase[0])
        + 0.16 * np.sin(xx / size * np.pi * freq[1] + phase[1])
        + 0.12 * np.cos(yy / size * np.pi * freq[2] + phase[2])
    )
    noise = rng.normal(0.0, 0.045, size=(size, size))
    arr = np.clip(base + noise, 0.0, 1.0)
    rgb = np.stack(
        [
            arr * rng.uniform(180, 235),
            arr * rng.uniform(150, 215),
            arr * rng.uniform(120, 190),
        ],
        axis=-1,
    )
    return Image.fromarray(np.uint8(np.clip(rgb, 0, 255))).filter(ImageFilter.GaussianBlur(0.7))


def _add_defect(img: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, Image.Image]:
    size = img.size[0]
    mask = Image.new("L", img.size, 0)
    draw = ImageDraw.Draw(mask)
    cx = int(rng.integers(size // 5, size * 4 // 5))
    cy = int(rng.integers(size // 5, size * 4 // 5))
    rx = int(rng.integers(size // 16, size // 7))
    ry = int(rng.integers(size // 16, size // 7))
    if rng.random() < 0.5:
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
    else:
        draw.rounded_rectangle((cx - rx, cy - ry, cx + rx, cy + ry), radius=max(2, rx // 2), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(float(rng.uniform(1.0, 2.5))))
    mask_arr = np.asarray(mask, dtype=np.float32) / 255.0
    defect = _texture(rng, size)
    defect_arr = np.asarray(defect, dtype=np.float32)
    img_arr = np.asarray(img, dtype=np.float32)
    # Keep defects subtle enough that full-bank nearest neighbor retrieval does
    # not saturate the benchmark, while still giving the supervised RAID filter
    # a localized target during its self-supervised denoising step.
    tint = img_arr.mean(axis=(0, 1)) + rng.normal(0.0, 38.0, size=3)
    patch = 0.58 * img_arr + 0.28 * defect_arr + 0.14 * tint
    out = img_arr * (1.0 - 0.62 * mask_arr[..., None]) + patch * (0.62 * mask_arr[..., None])
    hard_mask = (mask_arr > 0.25).astype(np.uint8) * 255
    return Image.fromarray(np.uint8(np.clip(out, 0, 255))), Image.fromarray(hard_mask, mode="L")


def synthesize_defect(img: Image.Image, seed: int) -> tuple[Image.Image, Image.Image]:
    """Create one deterministic localized defect for self-supervised training."""

    rng = np.random.default_rng(seed)
    return _add_defect(img.convert("RGB"), rng)


def generate_dataset(root: Path, *, size: int = 224, seed: int = 13) -> None:
    rng = np.random.default_rng(seed)
    splits = {"train": 36, "val": 16, "test": 32}
    manifest: dict[str, list[dict[str, object]]] = {k: [] for k in splits}
    for split, count in splits.items():
        for idx in range(count):
            normal = split == "train" or (split == "val" and idx < count // 2) or (split == "test" and idx < count // 2)
            image = _texture(rng, size)
            mask_path = None
            if not normal:
                image, mask = _add_defect(image, rng)
                mask_path = f"{split}/masks/{idx:04d}.png"
                (root / split / "masks").mkdir(parents=True, exist_ok=True)
                mask.save(root / mask_path)
            image_path = f"{split}/images/{idx:04d}.png"
            (root / split / "images").mkdir(parents=True, exist_ok=True)
            image.save(root / image_path)
            manifest[split].append(
                {
                    "image": image_path,
                    "mask": mask_path,
                    "label": 0 if normal else 1,
                    "category": "synthetic_texture",
                }
            )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/synthetic_textures"))
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    generate_dataset(args.root, size=args.size, seed=args.seed)


if __name__ == "__main__":
    main()
