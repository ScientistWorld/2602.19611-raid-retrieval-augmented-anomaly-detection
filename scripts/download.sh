#!/bin/bash
set -euo pipefail

# Estimated download size: 90 MB for DINOv2-small weights/config.
# Disk usage after extraction: about 95 MB. The smoke reproduction does not
# require external data; real industrial benchmarks should be placed here when
# a verified public MVTec/VisA URL is available.

cd /home/user
mkdir -p data/downloads/dinov2-small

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
