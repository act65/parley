#!/bin/sh
# Container entrypoint: maps environment variables to the node CLI (parley/node.py).
#   NODE_ID, NODE_ADDRESSES (required; addresses comma-separated host:port, ALL nodes, id order)
#   TOPOLOGY (star), N_ROUNDS (20), DATA (synthetic), MODEL (mlp), RESULTS_DIR (/app/results)
#   EXTRA_OVERRIDES: space-separated extra Hydra overrides, e.g. "local_steps=10 privacy.enabled=true"
#   PYTHON: interpreter (default /app/.venv/bin/python)
set -eu
: "${NODE_ID:?NODE_ID is required}"
: "${NODE_ADDRESSES:?NODE_ADDRESSES is required}"
# shellcheck disable=SC2086  # EXTRA_OVERRIDES is split into words on purpose
exec "${PYTHON:-/app/.venv/bin/python}" -m parley.node \
    "node.id=${NODE_ID}" \
    "node.addresses=[${NODE_ADDRESSES}]" \
    "topology.name=${TOPOLOGY:-star}" \
    "n_rounds=${N_ROUNDS:-20}" \
    "data=${DATA:-synthetic}" \
    "model=${MODEL:-mlp}" \
    "results_dir=${RESULTS_DIR:-/app/results}" \
    ${EXTRA_OVERRIDES:-} "$@"
