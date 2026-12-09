# Evaluation

`scripts/evaluate_train.sh` writes `scoring/scores_train.json` (visible slice)
and `scripts/evaluate_test.sh` writes `scoring/scores_test.json` (hidden slice).
Neither takes arguments.

## How a run is scored

Every directory under `outputs/` is a method. The evaluators never import
method code; they only read `outputs/<method>/predictions.jsonl` (format in
`problem.md`). Every number is recomputed from the raw image scores and maps.
Any other file a method writes is ignored.

## Slices

The 1725 MVTec AD test images are split into two disjoint slices by defect
type. Within each category, half of the defect types go to the visible slice
and the other half to the hidden slice. Normal test images, and the single
defect type of toothbrush, are split image by image.

| Slice | Images | Defective | Ground truth |
|---|---|---|---|
| Visible (`eval/train/gt`) | 781 | 550 | Visible to developers |
| Hidden (`eval/test/gt`) | 944 | 708 | Scored at test time |

The hidden slice holds defect types never seen in the visible slice, so
tuning on the visible slice does not transfer by memorization. Each evaluator
needs a prediction for every image of its slice. The hidden ids are not
revealed, so a submission should cover all 1725 test images.

## Metrics

Every metric is computed per category and then macro-averaged over the 15
categories, as in the paper. All are reported in percent and higher is better.

- **image_auroc, image_ap, image_f1max**: from `image_score`. Normal = 0,
  any defect = 1.
- **pixel_auroc, pixel_ap, pixel_f1max**: score maps are resized bilinearly to
  256x256 and compared with the 256x256 ground-truth masks over all pixels of
  all images in the category.
- **pixel_aupro**: the per-region overlap curve integrated up to a 30%
  pixel false-positive rate and normalized to [0, 100].

AP and F1-max are computed over unique thresholds, so tied scores give no
free credit. A constant map scores 50 AUROC and the defect-pixel rate in AP.

## Failure rule

A run fails if:

- `predictions.jsonl` is missing or unreadable;
- an image of the slice is missing or any image appears twice;
- a value is not finite;
- a map is not 2-D or is larger than 256 per side.

A failed run gets 0 in every metric. The reason is printed in the
evaluator log.
