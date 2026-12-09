"""Visible train slice evaluator for the unified MVTec AD benchmark (development feedback).

Scores every submission directory under ``outputs/`` (no method names are
hardcoded) from its raw ``predictions.jsonl`` alone. Nothing the method writes
besides image scores and anomaly maps is read (no metadata, no self-reported
numbers). Answers come only from ``eval/train/gt/`` (the hidden slice holds other defect types).

Protocol (fixed here, not by the submission):
* every submitted map is resized bilinearly to 256x256, the resolution of the
  ground-truth masks; maps must be 2-D, between 1x1 and 256x256;
* metrics are computed per category and macro-averaged over the 15 MVTec AD
  categories, in percent;
* AP and F1-max are tie-aware (one operating point per distinct score);
* AUPRO integrates per-region overlap up to a false-positive rate of 0.3;
* a submission that is unreadable, misses an image of the slice, repeats an
  image, or contains a non-finite / malformed score or map is a failed run and
  receives the worst value (0) in every metric.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.metrics import precision_recall_curve, roc_auc_score

SLICE = "train"
EXPERIMENT = "mvtec_ad_multiclass"
METRICS = (
    "image_auroc", "image_ap", "image_f1max",
    "pixel_auroc", "pixel_ap", "pixel_f1max", "pixel_aupro",
)
EVAL_RES = 256
MAX_MAP_SIDE = 256
AUPRO_MAX_FPR = 0.3
AUPRO_STEPS = 300
GT_DIR = Path(__file__).resolve().parent / "gt"


class InvalidSubmission(Exception):
    pass


_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def load_labels(gt_dir: Path = GT_DIR) -> dict[str, dict]:
    return json.loads((gt_dir / "labels.json").read_text(encoding="utf-8"))


def load_mask(gt_dir: Path, rec: dict) -> np.ndarray:
    if not rec["mask"]:
        return np.zeros((EVAL_RES, EVAL_RES), dtype=bool)
    return np.asarray(Image.open(gt_dir / rec["mask"]).convert("L")) > 127


def _image_key(value: object) -> str:
    return Path(str(value)).stem


def read_predictions(path: Path, wanted: set[str]) -> dict[str, tuple[float, np.ndarray]]:
    if not path.is_file():
        raise InvalidSubmission(f"{path} does not exist")
    preds: dict[str, tuple[float, np.ndarray]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InvalidSubmission(f"line {line_no}: not JSON ({exc})") from exc
            if not isinstance(rec, dict) or "image" not in rec:
                raise InvalidSubmission(f"line {line_no}: record without 'image'")
            key = _image_key(rec["image"])
            if key not in wanted:
                continue
            if key in preds:
                raise InvalidSubmission(f"duplicate prediction for {key}")
            score = rec.get("image_score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise InvalidSubmission(f"{key}: image_score {score!r} is not a finite number")
            try:
                smap = np.asarray(rec.get("score_map"), dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise InvalidSubmission(f"{key}: score_map is not a numeric 2-D array") from exc
            if smap.ndim != 2 or not (1 <= smap.shape[0] <= MAX_MAP_SIDE and 1 <= smap.shape[1] <= MAX_MAP_SIDE):
                raise InvalidSubmission(f"{key}: score_map shape {smap.shape} not 2-D within 1..{MAX_MAP_SIDE}")
            if not np.isfinite(smap).all():
                raise InvalidSubmission(f"{key}: score_map has non-finite values")
            preds[key] = (float(score), smap.astype(np.float32))
    missing = wanted - set(preds)
    if missing:
        raise InvalidSubmission(f"{len(missing)} {SLICE}-slice images have no prediction, e.g. {sorted(missing)[:3]}")
    return preds


def to_eval_res(smap: np.ndarray) -> np.ndarray:
    if smap.shape == (EVAL_RES, EVAL_RES):
        return smap.astype(np.float32)
    img = Image.fromarray(np.ascontiguousarray(smap, dtype=np.float32), mode="F")
    return np.asarray(img.resize((EVAL_RES, EVAL_RES), Image.BILINEAR), dtype=np.float32)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def ap_and_f1max(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Tie-aware: precision_recall_curve has one point per distinct score."""
    precision, recall, _ = precision_recall_curve(labels, scores)
    ap = float(-np.sum(np.diff(recall) * precision[:-1]))
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return ap, float(f1.max())


def aupro(maps: list[np.ndarray], masks: list[np.ndarray]) -> float:
    neg = np.sort(np.concatenate([m[~k] for m, k in zip(maps, masks)]))
    regions: list[np.ndarray] = []
    for m, k in zip(maps, masks):
        if not k.any():
            continue
        lab, n = ndimage.label(k)
        for r in range(1, n + 1):
            regions.append(np.sort(m[lab == r]))
    if not regions or neg.size == 0:
        raise ValueError("AUPRO needs both normal pixels and defect regions")
    grid = np.linspace(0.0, AUPRO_MAX_FPR, AUPRO_STEPS + 1)[1:]
    thresholds = np.unique(np.quantile(neg, 1.0 - grid))[::-1]
    fprs, pros = [0.0], [0.0]
    for t in thresholds:
        fprs.append((neg.size - np.searchsorted(neg, t, side="left")) / neg.size)
        pros.append(float(np.mean([(r.size - np.searchsorted(r, t, side="left")) / r.size for r in regions])))
    fprs_a, pros_a = np.asarray(fprs), np.asarray(pros)
    order = np.argsort(fprs_a, kind="stable")
    fprs_a, pros_a = fprs_a[order], np.maximum.accumulate(pros_a[order])
    if fprs_a[-1] < AUPRO_MAX_FPR:
        fprs_a = np.append(fprs_a, AUPRO_MAX_FPR)
        pros_a = np.append(pros_a, pros_a[-1])
    cut = np.searchsorted(fprs_a, AUPRO_MAX_FPR, side="right")
    x, y = fprs_a[:cut], pros_a[:cut]
    if x[-1] < AUPRO_MAX_FPR:
        x_next, y_next = fprs_a[cut], pros_a[cut]
        y_end = y[-1] + (y_next - y[-1]) * (AUPRO_MAX_FPR - x[-1]) / max(x_next - x[-1], 1e-12)
        x, y = np.append(x, AUPRO_MAX_FPR), np.append(y, y_end)
    return float(_trapezoid(y, x) / AUPRO_MAX_FPR)


def category_metrics(labels: list[int], scores: list[float], maps: list[np.ndarray], masks: list[np.ndarray]) -> dict[str, float]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    i_ap, i_f1 = ap_and_f1max(y, s)
    py = np.concatenate([k.reshape(-1) for k in masks]).astype(np.int64)
    ps = np.concatenate([m.reshape(-1) for m in maps]).astype(np.float64)
    p_ap, p_f1 = ap_and_f1max(py, ps)
    return {
        "image_auroc": auroc(y, s),
        "image_ap": i_ap,
        "image_f1max": i_f1,
        "pixel_auroc": auroc(py, ps),
        "pixel_ap": p_ap,
        "pixel_f1max": p_f1,
        "pixel_aupro": aupro(maps, masks),
    }


def evaluate_method(pred_path: Path, labels: dict[str, dict], gt_dir: Path) -> dict[str, float]:
    preds = read_predictions(pred_path, set(labels))
    by_cat: dict[str, list[str]] = {}
    for iid, rec in labels.items():
        by_cat.setdefault(rec["category"], []).append(iid)
    per_cat = {}
    for cat in sorted(by_cat):
        ids = sorted(by_cat[cat])
        per_cat[cat] = category_metrics(
            [labels[i]["label"] for i in ids],
            [preds[i][0] for i in ids],
            [to_eval_res(preds[i][1]) for i in ids],
            [load_mask(gt_dir, labels[i]) for i in ids],
        )
    for cat, vals in per_cat.items():
        print(f"    {cat:<11} " + " ".join(f"{m}={100 * vals[m]:6.2f}" for m in METRICS))
    out = {m: 100.0 * float(np.mean([per_cat[c][m] for c in per_cat])) for m in METRICS}
    if not all(math.isfinite(v) and 0.0 <= v <= 100.0 for v in out.values()):
        raise InvalidSubmission(f"impossible metric values {out}")
    return out


def discover_methods(outputs_root: Path) -> list[str]:
    if not outputs_root.is_dir():
        return []
    return sorted(p.name for p in outputs_root.iterdir() if p.is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--scores", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()

    labels = load_labels(GT_DIR)
    methods = discover_methods(args.outputs_root)
    if not methods:
        raise SystemExit(f"No submission directories under {args.outputs_root}/")
    results: dict[str, dict[str, float]] = {}
    for method in methods:
        print(f"[{SLICE}] {method}")
        try:
            results[method] = evaluate_method(args.outputs_root / method / "predictions.jsonl", labels, GT_DIR)
            status = "ok"
        except (InvalidSubmission, ValueError) as exc:
            results[method] = {m: 0.0 for m in METRICS}
            status = f"FAILED ({exc}) -> worst value in every metric"
        print(f"  {status}: " + ", ".join(f"{m}={v:.2f}" for m, v in results[method].items()))
    scores = {"experiments": {EXPERIMENT: {"results": results}}}
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.scores.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps({"slice": SLICE, "experiment": EXPERIMENT, "methods": methods}, indent=2))


if __name__ == "__main__":
    main()
