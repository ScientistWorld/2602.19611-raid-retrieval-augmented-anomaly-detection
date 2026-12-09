#!/bin/bash
# Hidden test slice: scores every submission directory under outputs/ against
# eval/test/gt and writes scoring/scores_test.json (overwritten). No arguments.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
python -m eval.test.evaluate --outputs-root "${OUTPUTS_ROOT:-outputs}" --scores scoring/scores_test.json
