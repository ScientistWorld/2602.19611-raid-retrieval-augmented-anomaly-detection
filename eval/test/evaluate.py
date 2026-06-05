from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from eval.metrics import average_precision, f1_max, roc_auc

SLICE = "test"
SLICE_PARITY = 1
SPLIT_SEED = "raid-eval-split-v1"


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_predictions(path: Path) -> dict[str, dict[str, object]]:
    records: dict[str, dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        pred = json.loads(line)
        image = str(pred["image"])
        if image in records:
            raise ValueError(f"duplicate prediction for {image} in {path}")
        records[image] = pred
    return records


def _defect_group(record: dict[str, object]) -> str:
    image = str(record["image"])
    parts = image.split("/")
    if len(parts) >= 3 and parts[1] == "test":
        return parts[2]
    return str(record.get("label", "unknown"))


def _split_records(records: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, int, str], list[dict[str, object]]] = defaultdict(list)
    for record in records:
        key = (str(record.get("category", "")), int(record["label"]), _defect_group(record))
        groups[key].append(record)

    selected: list[dict[str, object]] = []
    for key in sorted(groups):
        group = groups[key]
        group.sort(
            key=lambda record: hashlib.sha256(
                f"{SPLIT_SEED}:{record['image']}".encode("utf-8")
            ).hexdigest()
        )
        selected.extend(record for idx, record in enumerate(group) if idx % 2 == SLICE_PARITY)
    selected.sort(key=lambda record: str(record["image"]))
    return selected


def _experiment_category(experiment: str) -> str | None:
    if experiment.startswith("mvtec_") and experiment.endswith("_dinov2"):
        return experiment.removeprefix("mvtec_").removesuffix("_dinov2")
    return None


def _mask_array(root: Path, record: dict[str, object], shape: tuple[int, int]) -> np.ndarray:
    mask = record.get("mask")
    if not mask:
        return np.zeros(shape, dtype=np.uint8)
    img = Image.open(root / str(mask)).convert("L").resize((shape[1], shape[0]))
    return (np.asarray(img) > 127).astype(np.uint8)


def _connected_regions(mask: np.ndarray) -> list[np.ndarray]:
    mask = np.asarray(mask, dtype=bool)
    seen = np.zeros(mask.shape, dtype=bool)
    regions: list[np.ndarray] = []
    height, width = mask.shape
    for row in range(height):
        for col in range(width):
            if not mask[row, col] or seen[row, col]:
                continue
            stack = [(row, col)]
            coords: list[tuple[int, int]] = []
            seen[row, col] = True
            while stack:
                cur_row, cur_col = stack.pop()
                coords.append((cur_row, cur_col))
                for nxt_row, nxt_col in (
                    (cur_row - 1, cur_col),
                    (cur_row + 1, cur_col),
                    (cur_row, cur_col - 1),
                    (cur_row, cur_col + 1),
                ):
                    if (
                        0 <= nxt_row < height
                        and 0 <= nxt_col < width
                        and mask[nxt_row, nxt_col]
                        and not seen[nxt_row, nxt_col]
                    ):
                        seen[nxt_row, nxt_col] = True
                        stack.append((nxt_row, nxt_col))
            region = np.zeros(mask.shape, dtype=bool)
            rows, cols = zip(*coords)
            region[np.array(rows), np.array(cols)] = True
            regions.append(region)
    return regions


def _pixel_aupro(score_maps: list[np.ndarray], masks: list[np.ndarray], max_fpr: float = 0.3) -> float:
    regions: list[tuple[int, np.ndarray]] = []
    normal_scores: list[np.ndarray] = []
    for idx, mask in enumerate(masks):
        mask_bool = np.asarray(mask, dtype=bool)
        normal_scores.append(score_maps[idx][~mask_bool])
        for region in _connected_regions(mask_bool):
            regions.append((idx, region))

    if not regions:
        return float("nan")

    normal = np.concatenate([arr.reshape(-1) for arr in normal_scores if arr.size])
    if normal.size == 0:
        return float("nan")

    all_scores = np.concatenate([score_map.reshape(-1) for score_map in score_maps])
    thresholds = np.unique(all_scores)
    if thresholds.size > 256:
        thresholds = np.quantile(thresholds, np.linspace(0.0, 1.0, 256))
    thresholds = np.r_[np.inf, thresholds[::-1], -np.inf]

    fprs: list[float] = []
    pros: list[float] = []
    for threshold in thresholds:
        false_positive_rate = float((normal >= threshold).mean())
        if false_positive_rate > max_fpr:
            continue
        overlaps = [
            float((score_maps[idx][region] >= threshold).mean())
            for idx, region in regions
        ]
        fprs.append(false_positive_rate)
        pros.append(float(np.mean(overlaps)))

    if not fprs:
        return 0.0
    if fprs[-1] < max_fpr:
        fprs.append(max_fpr)
        pros.append(pros[-1])
    return float(np.trapz(pros, fprs) / max_fpr)


def _resource_metrics(predictions_path: Path) -> dict[str, float]:
    metadata_path = predictions_path.parent / "metadata.json"
    metadata = _read_json(metadata_path) if metadata_path.exists() else {}
    return {
        "retrieval_candidates_per_patch": float(metadata.get("retrieval_candidates_per_patch", 36 * 16 * 16)),
        "train_images": float(metadata.get("train_images", 36)),
    }


def evaluate_predictions(dataset_root: Path, predictions_path: Path, experiment: str) -> dict[str, float]:
    manifest = _read_json(dataset_root / "manifest.json")
    manifest_records = list(manifest["test"])  # type: ignore[index]
    category = _experiment_category(experiment)
    if category is not None:
        manifest_records = [
            record
            for record in manifest_records
            if str(record.get("category", "")) == category
        ]
    records = _split_records(manifest_records)
    if not records:
        raise ValueError(f"No {SLICE} records found for experiment {experiment} in {dataset_root}")
    predictions = _read_predictions(predictions_path)

    missing = [str(record["image"]) for record in records if str(record["image"]) not in predictions]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"{predictions_path} is missing {len(missing)} {SLICE} predictions: {preview}")

    image_scores: list[float] = []
    image_labels: list[int] = []
    pixel_scores: list[np.ndarray] = []
    pixel_labels: list[np.ndarray] = []
    score_maps: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for record in records:
        pred = predictions[str(record["image"])]
        score_map = np.asarray(pred["score_map"], dtype=np.float32)
        image_scores.append(float(pred["image_score"]))
        image_labels.append(int(record["label"]))
        mask = _mask_array(dataset_root, record, score_map.shape)
        score_maps.append(score_map)
        masks.append(mask)
        pixel_scores.append(score_map.reshape(-1))
        pixel_labels.append(mask.reshape(-1))

    ps = np.concatenate(pixel_scores)
    pl = np.concatenate(pixel_labels)
    metrics = {
        "image_auroc": roc_auc(np.array(image_scores), np.array(image_labels)) * 100.0,
        "image_ap": average_precision(np.array(image_scores), np.array(image_labels)) * 100.0,
        "image_f1max": f1_max(np.array(image_scores), np.array(image_labels)) * 100.0,
        "pixel_auroc": roc_auc(ps, pl) * 100.0,
        "pixel_ap": average_precision(ps, pl) * 100.0,
        "pixel_f1max": f1_max(ps, pl) * 100.0,
        "pixel_aupro": _pixel_aupro(score_maps, masks) * 100.0,
    }
    metrics.update(_resource_metrics(predictions_path))
    return metrics


def discover_methods(outputs_root: Path) -> list[str]:
    methods = [
        path.parent.name
        for path in outputs_root.glob("*/predictions.jsonl")
        if path.is_file()
    ]
    return sorted(set(methods))


def methods_from_train_scores(train_scores: Path, experiment: str) -> list[str]:
    scores = _read_json(train_scores)
    experiments = scores.get("experiments", scores)
    if not isinstance(experiments, dict):
        raise ValueError(f"{train_scores} does not contain an experiments mapping")

    method_names: set[str] = set()
    exp_entry = experiments.get(experiment)
    if isinstance(exp_entry, dict) and isinstance(exp_entry.get("results"), dict):
        method_names.update(str(name) for name in exp_entry["results"])
    else:
        for entry in experiments.values():
            if isinstance(entry, dict) and isinstance(entry.get("results"), dict):
                method_names.update(str(name) for name in entry["results"])
    return sorted(method_names)


def _merge_scores(scores_path: Path, experiment: str, results: dict[str, dict[str, float]]) -> dict[str, object]:
    if scores_path.exists():
        scores = _read_json(scores_path)
        if "experiments" not in scores:
            scores = {"experiments": scores}
    else:
        scores = {"experiments": {}}
    experiments = scores.setdefault("experiments", {})
    exp_entry = experiments.setdefault(experiment, {"results": {}})  # type: ignore[union-attr]
    exp_results = exp_entry.setdefault("results", {})  # type: ignore[union-attr]
    for method_name, metrics in results.items():
        exp_results[method_name] = metrics
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the held-out test slice of method prediction artifacts.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--experiment", default="mvtec_bottle_dinov2")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--train-scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    if args.train_scores.exists():
        methods = methods_from_train_scores(args.train_scores, args.experiment)
        if not methods:
            raise SystemExit(f"No method entries found in {args.train_scores}")
    else:
        methods = discover_methods(args.outputs_root)
    if not methods:
        raise SystemExit(f"No prediction artifacts found under {args.outputs_root}/*/predictions.jsonl")

    missing_artifacts = [
        method_name
        for method_name in methods
        if not (args.outputs_root / method_name / "predictions.jsonl").is_file()
    ]
    if missing_artifacts:
        joined = ", ".join(missing_artifacts)
        raise SystemExit(f"Missing prediction artifacts for train-scored methods: {joined}")

    results = {
        method_name: evaluate_predictions(
            args.dataset_root,
            args.outputs_root / method_name / "predictions.jsonl",
            args.experiment,
        )
        for method_name in methods
    }
    scores = _merge_scores(args.scores, args.experiment, results)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps({"slice": SLICE, "experiment": args.experiment, "methods": methods}, indent=2))


if __name__ == "__main__":
    main()
