#!/usr/bin/env bash
# =============================================================================
# run.sh  (runs on the HOST)
# -----------------------------------------------------------------------------
# One command to build the image and run the full pipeline via docker compose.
#
#   ./scripts/run.sh
#
# Equivalent to `docker compose up --build`, but also does a friendly
# pre-flight check that videos/input.mp4 exists.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

if [[ ! -s videos/input.mp4 ]]; then
    echo "WARNING: videos/input.mp4 not found."
    echo "         Copy your evaluation clip there before running, e.g.:"
    echo "           cp /path/to/your/clip.mp4 videos/input.mp4"
    echo ""
fi

# Prefer the modern 'docker compose', fall back to legacy 'docker-compose'.
if docker compose version >/dev/null 2>&1; then
    exec docker compose up --build
else
    exec docker-compose up --build
fi
