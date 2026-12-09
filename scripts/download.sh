#!/bin/bash
# Fetch every external artifact from its public source (idempotent).
#  - DINOv2-small weights (~90 MB), the frozen backbone fixed by the benchmark.
#  - MVTec AD (~5.0 GB archive). It is unpacked by data/mvtec.py into
#    data/mvtec_ad/ (normal train images per category + anonymised test images,
#    no masks, no labels) and the archive is then DELETED, so no ground truth
#    stays on the method side. The evaluation answers ship in eval/*/gt/.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p data/downloads/dinov2-small
fetch() {
  local dst="data/downloads/dinov2-small/$1"
  if [ ! -f "$dst" ]; then
    curl -L --fail "https://huggingface.co/facebook/dinov2-small/resolve/main/$1" -o "$dst.part"
    mv "$dst.part" "$dst"
  fi
}
fetch config.json
fetch preprocessor_config.json
fetch model.safetensors

if [ ! -f data/mvtec_ad/.complete ]; then
  ARCHIVE=data/downloads/mvtec_ad/mvtec_anomaly_detection.tar.xz
  mkdir -p data/downloads/mvtec_ad
  if [ ! -f "$ARCHIVE" ]; then
    curl -L --fail https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/resolve/main/mvtec_anomaly_detection.tar.xz \
      -o "$ARCHIVE.part"
    mv "$ARCHIVE.part" "$ARCHIVE"
  fi
  echo "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d  $ARCHIVE" | sha256sum -c -
  python3 -m data.mvtec --archive "$ARCHIVE" --root data/mvtec_ad
  rm -f "$ARCHIVE"
fi
