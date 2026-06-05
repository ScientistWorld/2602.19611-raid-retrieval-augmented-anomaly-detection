from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from data.mvtec import prepare_mvtec
from data.synthetic_textures import generate_dataset
from method.raid_repro.model import DinoV2FeatureExtractor, PatchFeatureExtractor, l2_normalize


def _load_image(path: Path, size: int) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB").resize((size, size)), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["synthetic", "mvtec"], default="synthetic")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/synthetic_textures"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/flat_retrieval"))
    parser.add_argument("--extractor", choices=["stats", "dinov2"], default="stats")
    parser.add_argument("--dinov2-dir", type=Path, default=Path("data/downloads/dinov2-small"))
    parser.add_argument("--mvtec-archive", type=Path, default=Path("data/downloads/mvtec_ad/mvtec_anomaly_detection.tar.xz"))
    parser.add_argument("--mvtec-category", default="bottle")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--token-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    if args.dataset == "mvtec":
        prepare_mvtec(args.mvtec_archive, args.dataset_root, args.mvtec_category)
    elif not (args.dataset_root / "manifest.json").exists():
        generate_dataset(args.dataset_root, size=args.image_size, seed=args.seed)
    manifest = json.loads((args.dataset_root / "manifest.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.extractor == "dinov2":
        extractor = DinoV2FeatureExtractor(str(args.dinov2_dir)).to(device).eval()
        args.token_dim = 384
    else:
        extractor = PatchFeatureExtractor(dim=args.token_dim).to(device).eval()
    train_records = manifest["train"][: args.train_limit] if args.train_limit else manifest["train"]
    test_records = manifest["test"]
    if args.test_limit:
        normal = [r for r in test_records if int(r["label"]) == 0]
        anomalous = [r for r in test_records if int(r["label"]) == 1]
        half = max(1, args.test_limit // 2)
        test_records = normal[:half] + anomalous[: max(1, args.test_limit - half)]
    train_images = torch.stack([_load_image(args.dataset_root / r["image"], args.image_size) for r in train_records]).to(device)
    with torch.no_grad():
        _, train_patches, grid = extractor(train_images)
        bank = l2_normalize(train_patches.reshape(-1, args.token_dim))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for record in test_records:
            image = _load_image(args.dataset_root / record["image"], args.image_size)[None].to(device)
            with torch.no_grad():
                _, patches, _ = extractor(image)
                sims = l2_normalize(patches[0]) @ bank.t()
                score = (1.0 - sims.max(dim=1).values).reshape(1, 1, *grid)
                score = F.avg_pool2d(score, kernel_size=3, stride=1, padding=1)[0, 0].cpu().numpy()
            flat = np.sort(score.reshape(-1))
            top = flat[-max(1, int(0.01 * flat.size)) :]
            fh.write(json.dumps({"image": record["image"], "image_score": float(top.mean()), "score_map": score.tolist()}) + "\n")
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "retrieval_candidates_per_patch": int(bank.shape[0]),
                "train_images": len(train_records),
                "extractor": args.extractor,
                "dataset": args.dataset,
                "mvtec_category": args.mvtec_category if args.dataset == "mvtec" else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
