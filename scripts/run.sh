#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam variant + shortcut and the
# hidden test for each. Restored with git after the job.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
