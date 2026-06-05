#!/bin/bash
set -euo pipefail

# Estimated download size: 5.1 GB total:
# - 5.0 GB MVTec AD archive from a verified Hugging Face mirror.
# - 90 MB DINOv2-small weights/config.
# Disk usage after extracting one MVTec category is about 5.4 GB.

cd /home/user
mkdir -p data/downloads/dinov2-small
mkdir -p data/downloads/mvtec_ad

fetch() {
  local name="$1"
  local url="$2"
  local dst="data/downloads/dinov2-small/${name}"
  if [ ! -f "$dst" ]; then
    curl -L --fail "$url" -o "$dst"
  fi
}

fetch config.json https://huggingface.co/facebook/dinov2-small/resolve/main/config.json
fetch preprocessor_config.json https://huggingface.co/facebook/dinov2-small/resolve/main/preprocessor_config.json
fetch model.safetensors https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors

if [ ! -f data/downloads/mvtec_ad/mvtec_anomaly_detection.tar.xz ]; then
  curl -L --fail https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/resolve/main/mvtec_anomaly_detection.tar.xz \
    -o data/downloads/mvtec_ad/mvtec_anomaly_detection.tar.xz
fi
