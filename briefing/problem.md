# Problem

Industrial anomaly detection learns from normal training images and identifies anomalous test images and anomalous pixels. The reusable task is to score test images with an anomaly map and an image-level anomaly score.

Inputs:
- Normal training images for one visual category.
- Test images containing normal and defective examples.
- Pixel masks for defective test images, used only by evaluation.

Outputs:
- A prediction artifact with one record per test image.
- Each record must contain the image path, an image-level anomaly score, and a dense anomaly score map.

The smoke benchmark in this workspace uses deterministic textured synthetic data because a verified direct MVTec AD archive URL was not available during this turn. The task remains non-trivial: anomalies are localized texture/color disruptions on structured normal textures.
