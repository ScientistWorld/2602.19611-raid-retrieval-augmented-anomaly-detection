#!/bin/bash
# Flat nearest-neighbour retrieval baseline over the 80-template-per-class memory.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m baseline.flat_knn --output-dir outputs/flat_knn "$@"
