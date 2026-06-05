from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from eval.metrics import average_precision, f1_max, roc_auc


def _read_predictions(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mask_array(root: Path, record: dict[str, object], shape: tuple[int, int]) -> np.ndarray:
    mask = record.get("mask")
    if not mask:
        return np.zeros(shape, dtype=np.uint8)
    img = Image.open(root / str(mask)).convert("L").resize((shape[1], shape[0]))
    return (np.asarray(img) > 127).astype(np.uint8)


def evaluate_run(dataset_root: Path, predictions: Path) -> dict[str, float]:
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    records = {str(r["image"]): r for r in manifest["test"]}
    preds = _read_predictions(predictions)
    image_scores, image_labels = [], []
    pixel_scores, pixel_labels = [], []
    for pred in preds:
        rec = records[str(pred["image"])]
        score_map = np.asarray(pred["score_map"], dtype=np.float32)
        image_scores.append(float(pred["image_score"]))
        image_labels.append(int(rec["label"]))
        mask = _mask_array(dataset_root, rec, score_map.shape)
        pixel_scores.append(score_map.reshape(-1))
        pixel_labels.append(mask.reshape(-1))
    ps = np.concatenate(pixel_scores)
    pl = np.concatenate(pixel_labels)
    return {
        "image_auroc": roc_auc(np.array(image_scores), np.array(image_labels)) * 100.0,
        "image_ap": average_precision(np.array(image_scores), np.array(image_labels)) * 100.0,
        "image_f1max": f1_max(np.array(image_scores), np.array(image_labels)) * 100.0,
        "pixel_auroc": roc_auc(ps, pl) * 100.0,
        "pixel_ap": average_precision(ps, pl) * 100.0,
        "pixel_f1max": f1_max(ps, pl) * 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("data/synthetic_textures"))
    parser.add_argument("--experiment", default="synthetic_texture_smoke")
    parser.add_argument("--method-name", default="raid_repro")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()
    metrics = evaluate_run(args.dataset_root, args.predictions)
    metadata_path = args.predictions.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    if args.method_name == "raid_repro":
        metrics["retrieval_candidates_per_patch"] = float(metadata.get("retrieval_candidates_per_patch", 150))
        metrics["train_images"] = float(metadata.get("train_images", 36))
    else:
        metrics["retrieval_candidates_per_patch"] = 36 * 16 * 16
        metrics["train_images"] = 36
    scores = {"experiments": {args.experiment: {"results": {args.method_name: metrics}}}}
    if args.scores.exists():
        old = json.loads(args.scores.read_text(encoding="utf-8"))
        scores = old if "experiments" in old else {"experiments": old}
        scores["experiments"].setdefault(args.experiment, {"results": {}})
        scores["experiments"][args.experiment].setdefault("results", {})
        scores["experiments"][args.experiment]["results"][args.method_name] = metrics
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
