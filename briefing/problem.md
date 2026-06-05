# Problem

Industrial anomaly detection learns from normal training images and identifies anomalous test images and anomalous pixels. The reusable task is to score test images with an anomaly map and an image-level anomaly score.

Inputs:
- Normal training images for one visual category.
- Test images containing normal and defective examples.
- Pixel masks for defective test images, used only by evaluation.

Outputs:
- A prediction artifact with one record per test image.
- Each record must contain the image path, an image-level anomaly score, and a dense anomaly score map.

The primary benchmark in this workspace uses the MVTec AD bottle category with a verified Hugging Face mirror of the public MVTec AD archive. A deterministic synthetic texture benchmark remains available as a lightweight smoke setting, but it is not the primary target.
