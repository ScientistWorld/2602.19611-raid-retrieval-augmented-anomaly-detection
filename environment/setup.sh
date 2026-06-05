#!/bin/bash
set -e

uv pip install --system \
  numpy \
  pillow \
  torch \
  torchvision \
  scikit-learn \
  scikit-image \
  tqdm \
  pyyaml
