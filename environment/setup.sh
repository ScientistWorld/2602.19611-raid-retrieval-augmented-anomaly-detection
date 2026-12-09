#!/bin/bash
set -e

uv pip install --system \
  numpy \
  pillow \
  torch \
  torchvision \
  transformers \
  safetensors \
  scikit-learn \
  scikit-image \
  scipy \
  tqdm \
  pyyaml
