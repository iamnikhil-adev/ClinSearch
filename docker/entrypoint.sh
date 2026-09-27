#!/bin/sh
set -e

# Determine index directory and target index ID from environment or defaults
INDEX_DIR="${CLINSEARCH_INDEX_DIR:-/app/data/indexes}"
DEFAULT_INDEX_ID="${CLINSEARCH_DEFAULT_INDEX_ID:-demo_v1}"
TARGET_INDEX_DIR="${INDEX_DIR}/${DEFAULT_INDEX_ID}"

# If demo index is missing or unseeded, run deterministic zero-network demo seed
if [ ! -f "${TARGET_INDEX_DIR}/manifest.json" ]; then
    echo "Demo index '${DEFAULT_INDEX_ID}' not found at ${TARGET_INDEX_DIR}. Bootstrapping demo seed..."
    clinsearch demo-seed --index-id "${DEFAULT_INDEX_ID}"
fi

# Hand off to the requested container command (defaults to clinsearch serve)
exec "$@"
