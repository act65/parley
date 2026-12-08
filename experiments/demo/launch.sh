#!/usr/bin/env bash
# Run the headline experiment on a machine whose copy of the code has no .git (vm-run).
#   bash experiments/demo/launch.sh COMMIT [run.py arguments, e.g. --scale full --workers 22]
# COMMIT (from `git rev-parse HEAD` on the machine that synced the code) is stamped into every
# result's provenance via PARLEY_GIT_COMMIT. Fetches the FEMNIST cache first if it is missing.
set -euo pipefail
export PARLEY_GIT_COMMIT="$1"
shift
export FEMNIST_DIR="${FEMNIST_DIR:-$HOME/data/femnist}"
uv sync --extra dev -q
if [ ! -f "$FEMNIST_DIR/meta.json" ]; then
    uv run python scripts/get_femnist.py --out "$FEMNIST_DIR"
fi
uv run python experiments/demo/run.py "$@"
