# Reference method (RAID)

Code: `method/raid_repro/` (run with `scripts/method.sh`). The official
repository is in `method/RAID` for reference.

## 1. Hierarchical vector database

Built from the frozen DINOv2-S tokens (448x448 input, 32x32 patch grid) of
80 normal templates per category. It has three levels:

- class prototypes: the mean CLS token per category;
- 50 semantic prototypes per category: spherical k-means over patch tokens;
- instance tokens: every template patch token, indexed under its semantic
  prototype.

## 2. Hierarchical retrieval

1. The query CLS token picks the category.
2. Each query patch retrieves its K'=5 nearest semantic prototypes.
3. Inside those prototypes' instance lists, it retrieves the K=150 nearest
   instance tokens.
4. The sorted cosine distances form a 150-channel cost volume. The nearest
   semantic prototype is kept as guidance.

## 3. Guided Mixture-of-Experts filter

- Stage 1 fuses the query tokens with the semantic guidance. A zero-initialized
  router picks the top-2 of 3 convolutional experts (sparse routing).
- Stage 2 has 3 denoising experts. Each has a cross-attention branch from the
  guidance to the cost volume, with a convolutional confidence gate and a conv
  head. A router over cat(guidance, cost) weights the experts. Experts are
  averaged for the first 30% of epochs, then routed densely.
- Training:
  - all normal training images, with on-the-fly synthetic anomalies (Perlin
    masks, self-augmented texture, no external data);
  - binary focal loss (alpha 0.5, gamma 4) plus 0.005 x routing balance loss;
  - Adam at lr 1e-4, batch 16, 100 epochs.

## 4. Output

- Anomaly map = filter output + minimum matching cost, upsampled to 256 and
  blurred with Gaussian sigma 4.
- Image score = mean of the top 1% map cells.

`raid_no_filter` is the same pipeline without the filter: the map is the
minimum matching cost.
