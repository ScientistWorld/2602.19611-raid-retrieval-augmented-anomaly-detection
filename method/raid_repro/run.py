from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from data.mvtec import prepare_mvtec
from data.synthetic_textures import generate_dataset, synthesize_defect
from method.raid_repro.model import DinoV2FeatureExtractor, GuidedCostMoE, PatchFeatureExtractor, build_index, retrieve_cost_volume


def _load_manifest(root: Path, split: str) -> list[dict[str, object]]:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))[split]


def _load_image(path: Path, size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((size, size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def _load_mask(root: Path, record: dict[str, object], grid: tuple[int, int], size: int) -> torch.Tensor:
    if not record.get("mask"):
        return torch.zeros(1, *grid)
    mask = Image.open(root / str(record["mask"])).convert("L").resize((size, size))
    ten = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32))[None, None]
    return F.interpolate(ten, size=grid, mode="nearest")[0]


def _extract_batch(extractor: PatchFeatureExtractor, root: Path, records: list[dict[str, object]], size: int, device: torch.device):
    images = torch.stack([_load_image(root / str(r["image"]), size) for r in records]).to(device)
    return extractor(images)


def _synthetic_training_batch(
    root: Path,
    records: list[dict[str, object]],
    size: int,
    grid: tuple[int, int],
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    images, masks = [], []
    for offset, record in enumerate(records):
        normal = Image.open(root / str(record["image"])).convert("RGB").resize((size, size))
        images.append(torch.from_numpy(np.asarray(normal, dtype=np.float32) / 255.0).permute(2, 0, 1))
        masks.append(torch.zeros(1, *grid))
        defect, mask = synthesize_defect(normal, seed + offset)
        images.append(torch.from_numpy(np.asarray(defect, dtype=np.float32) / 255.0).permute(2, 0, 1))
        mask_tensor = torch.from_numpy((np.asarray(mask.resize((size, size))) > 127).astype(np.float32))[None, None]
        masks.append(F.interpolate(mask_tensor, size=grid, mode="nearest")[0])
    return torch.stack(images).to(device), torch.stack(masks).to(device)


def _normalized_min_cost(cost: torch.Tensor) -> torch.Tensor:
    base = cost.min(dim=1, keepdim=True).values
    flat = base.flatten(1)
    lo = flat.min(dim=1).values[:, None, None, None]
    hi = flat.max(dim=1).values[:, None, None, None]
    return (base - lo) / (hi - lo + 1e-6)


def _image_score(score_map: np.ndarray) -> float:
    flat = np.sort(score_map.reshape(-1))
    top = flat[-max(1, int(0.01 * flat.size)) :]
    return float(top.mean())


def train_and_predict(args: argparse.Namespace) -> None:
    if args.dataset == "mvtec":
        prepare_mvtec(args.mvtec_archive, args.dataset_root, args.mvtec_category)
    elif not (args.dataset_root / "manifest.json").exists():
        generate_dataset(args.dataset_root, size=args.image_size, seed=args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if args.extractor == "dinov2":
        extractor = DinoV2FeatureExtractor(str(args.dinov2_dir)).to(device).eval()
        args.token_dim = 384
    else:
        extractor = PatchFeatureExtractor(dim=args.token_dim).to(device).eval()
    train_records = _load_manifest(args.dataset_root, "train")
    val_records = _load_manifest(args.dataset_root, "val")
    test_records = _load_manifest(args.dataset_root, "test")
    if args.train_limit:
        train_records = train_records[: args.train_limit]
    if args.test_limit:
        normal = [r for r in test_records if int(r["label"]) == 0]
        anomalous = [r for r in test_records if int(r["label"]) == 1]
        half = max(1, args.test_limit // 2)
        test_records = normal[:half] + anomalous[: max(1, args.test_limit - half)]

    with torch.no_grad():
        train_cls, train_patch, grid = _extract_batch(extractor, args.dataset_root, train_records, args.image_size, device)
    index = build_index(
        train_cls,
        train_patch,
        grid,
        class_ids=[str(record.get("category", "default")) for record in train_records],
        n_semantic=args.semantic_prototypes,
        k_instances=args.k_instances,
        k_semantic=args.k_semantic,
    )
    model = GuidedCostMoE(
        args.token_dim,
        args.k_instances,
        hidden=args.hidden,
        experts=3,
        residual_scale=args.residual_scale,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        total = 0.0
        for start in range(0, len(train_records), args.batch_size):
            batch_records = train_records[start : start + args.batch_size]
            batch_images, labels = _synthetic_training_batch(
                args.dataset_root,
                batch_records,
                args.image_size,
                grid,
                device,
                args.seed + epoch * 1000 + start,
            )
            cls_batch, patches, _ = extractor(batch_images)
            cost, semantic = retrieve_cost_volume(cls_batch, patches, index)
            query = patches.transpose(1, 2).reshape(batch_images.shape[0], args.token_dim, *grid)
            logits, weights = model(query, semantic, cost)
            pos = labels.sum().clamp_min(1.0)
            neg = (labels.numel() - labels.sum()).clamp_min(1.0)
            pos_weight = (neg / pos).clamp(max=40.0)
            bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none", pos_weight=pos_weight)
            prob = torch.sigmoid(logits)
            focal = (0.25 * labels + 0.75 * (1 - labels)) * (prob - labels).abs().pow(2.0) * bce
            balance = ((weights.mean(dim=(0, 2, 3)) - 1.0 / weights.shape[1]) ** 2).mean()
            loss = focal.mean() + 0.005 * balance
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        print(f"epoch={epoch + 1} loss={total / max(1, len(train_records)):.6f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metadata.json").write_text(
        json.dumps(
            {
                "retrieval_candidates_per_patch": args.k_instances,
                "semantic_prototypes": args.semantic_prototypes,
                "semantic_candidates_per_patch": args.k_semantic,
                "train_images": len(train_records),
                "extractor": args.extractor,
                "dataset": args.dataset,
                "mvtec_category": args.mvtec_category if args.dataset == "mvtec" else None,
                "residual_scale": args.residual_scale,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ckpt = {
        "model": model.state_dict(),
        "grid": grid,
        "config": vars(args),
    }
    torch.save(ckpt, args.output_dir / "guided_cost_moe.pt")
    raw_fh = None
    if args.raw_output_dir:
        args.raw_output_dir.mkdir(parents=True, exist_ok=True)
        (args.raw_output_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "retrieval_candidates_per_patch": args.k_instances,
                    "semantic_prototypes": args.semantic_prototypes,
                    "semantic_candidates_per_patch": args.k_semantic,
                    "train_images": len(train_records),
                    "extractor": args.extractor,
                    "dataset": args.dataset,
                    "mvtec_category": args.mvtec_category if args.dataset == "mvtec" else None,
                    "ablation": "hierarchical_retrieval_before_guided_filter",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        raw_fh = (args.raw_output_dir / "predictions.jsonl").open("w", encoding="utf-8")
    with (args.output_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        try:
            for record in test_records:
                with torch.no_grad():
                    cls_batch, patches, _ = _extract_batch(extractor, args.dataset_root, [record], args.image_size, device)
                    cost, semantic = retrieve_cost_volume(cls_batch, patches, index)
                    query = patches.transpose(1, 2).reshape(1, args.token_dim, *grid)
                    logits, _ = model(query, semantic, cost)
                    score_map = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
                    raw_map = _normalized_min_cost(cost)[0, 0].detach().cpu().numpy()
                fh.write(
                    json.dumps({"image": record["image"], "image_score": _image_score(score_map), "score_map": score_map.tolist()})
                    + "\n"
                )
                if raw_fh:
                    raw_fh.write(
                        json.dumps({"image": record["image"], "image_score": _image_score(raw_map), "score_map": raw_map.tolist()})
                        + "\n"
                    )
        finally:
            if raw_fh:
                raw_fh.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["synthetic", "mvtec"], default="synthetic")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/synthetic_textures"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/raid_repro"))
    parser.add_argument("--raw-output-dir", type=Path, default=None)
    parser.add_argument("--extractor", choices=["stats", "dinov2"], default="stats")
    parser.add_argument("--dinov2-dir", type=Path, default=Path("data/downloads/dinov2-small"))
    parser.add_argument("--mvtec-archive", type=Path, default=Path("data/downloads/mvtec_ad/mvtec_anomaly_detection.tar.xz"))
    parser.add_argument("--mvtec-category", default="bottle")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--token-dim", type=int, default=64)
    parser.add_argument("--semantic-prototypes", type=int, default=16)
    parser.add_argument("--k-semantic", type=int, default=5)
    parser.add_argument("--k-instances", type=int, default=150)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=13)
    train_and_predict(parser.parse_args())


if __name__ == "__main__":
    main()
