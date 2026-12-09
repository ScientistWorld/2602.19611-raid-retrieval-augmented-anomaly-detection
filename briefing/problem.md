# Problem

Unsupervised industrial anomaly detection in the **unified (multi-class) setting**:
one model, built only from normal images, must detect and localize defects in
images of all 15 MVTec AD categories (bottle, cable, capsule, carpet, grid,
hazelnut, leather, metal_nut, pill, screw, tile, toothbrush, transistor, wood,
zipper).

## Data (prepared by `scripts/download.sh` -> `python -m data.mvtec`)

- `data/mvtec_ad/<category>/train/good/*.png`: 3629 normal training images,
  with their category known. These are the only images a method may learn from.
- `data/mvtec_ad/test/<id>.png`: 1725 test images in one flat folder. The id
  is a hash of the file bytes. Category, defect type, label and mask are
  withheld. A method must infer the category itself if it needs it.
- `data/mvtec_ad/manifest.json` lists both sets.
- `data.mvtec.template_images(manifest, 80, seed=0)` gives the fixed list of
  80 normal images per category. Any memory or retrieval database consulted
  at test time must come from this list (see `scoring/CONSTRAINTS.md`).
- Shared helpers in `data/backbone.py`:
  - image loading at 256x256;
  - the frozen DINOv2 ViT-S/14 feature extractor from
    `data/downloads/dinov2-small` (the only pretrained network allowed);
  - Gaussian smoothing;
  - a writer for the output format.

## Output contract

Each method writes `outputs/<method_name>/predictions.jsonl`, one JSON object per
line and one line per test image (all 1725):

```json
{"image": "<id>", "image_score": 0.73, "score_map": [[...], ...]}
```

- `image`: the test id (`"test/<id>.png"` is also accepted).
- `image_score`: a finite float; higher means more anomalous.
- `score_map`: a 2-D list of finite floats.
  - Higher means more anomalous.
  - Any size from 1x1 to 256x256 is accepted.
  - The map covers the whole image and is resized bilinearly to 256x256 for
    scoring.

A submission that misses a scored image, repeats one, or contains a non-finite
value is a failed run and gets the worst score in every metric.

## What is being measured

How well the method ranks defective images above normal ones, and how well
its anomaly maps separate defective pixels from normal ones. This includes
small and thin defects, measured per region. Development scores on the
visible half of the test set come from `scripts/evaluate_train.sh`. The
hidden half is scored by `scripts/evaluate_test.sh`.
