from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from data.synthetic_textures import generate_dataset
from method.raid_repro.model import PatchFeatureExtractor, l2_normalize


def _load_image(path: Path, size: int) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("data/synthetic_textures"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/flat_retrieval"))
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--token-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if not (args.dataset_root / "manifest.json").exists():
        generate_dataset(args.dataset_root, size=args.image_size, seed=args.seed)
    manifest = json.loads((args.dataset_root / "manifest.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = PatchFeatureExtractor(dim=args.token_dim).to(device).eval()
    train_images = torch.stack([_load_image(args.dataset_root / r["image"], args.image_size) for r in manifest["train"]]).to(device)
    with torch.no_grad():
        _, train_patches, grid = extractor(train_images)
        bank = l2_normalize(train_patches.reshape(-1, args.token_dim))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for record in manifest["test"]:
            image = _load_image(args.dataset_root / record["image"], args.image_size)[None].to(device)
            with torch.no_grad():
                _, patches, _ = extractor(image)
                sims = l2_normalize(patches[0]) @ bank.t()
                score = (1.0 - sims.max(dim=1).values).reshape(1, 1, *grid)
                score = F.avg_pool2d(score, kernel_size=3, stride=1, padding=1)[0, 0].cpu().numpy()
            flat = np.sort(score.reshape(-1))
            top = flat[-max(1, int(0.01 * flat.size)) :]
            fh.write(json.dumps({"image": record["image"], "image_score": float(top.mean()), "score_map": score.tolist()}) + "\n")


if __name__ == "__main__":
    main()
