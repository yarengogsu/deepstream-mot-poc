#!/usr/bin/env bash
# =============================================================================
# entrypoint.sh  (runs INSIDE the container)
# -----------------------------------------------------------------------------
# 1. Ensures the PeopleNet detector model is present (downloads it once).
# 2. Runs the DeepStream MOT application.
# =============================================================================
set -euo pipefail

cd /workspace

INPUT_VIDEO="${INPUT_VIDEO:-/workspace/videos/input.mp4}"

echo "=================================================================="
echo " DeepStream MOT PoC  -  PeopleNet detector + NvDCF tracker"
echo "=================================================================="

# --- 1. Models ---------------------------------------------------------------
if [[ ! -s /workspace/models/peoplenet/resnet34_peoplenet.onnx ]]; then
    echo "==> PeopleNet model missing - downloading..."
    ./scripts/download_models.sh
else
    echo "==> PeopleNet model already present - skipping download"
fi

# --- 2. Input check ----------------------------------------------------------
if [[ ! -s "${INPUT_VIDEO}" ]]; then
    echo ""
    echo "ERROR: no input video found at ${INPUT_VIDEO}"
    echo "       Put your evaluation clip at  videos/input.mp4  and re-run."
    echo "       (Use the SAME clip you run through YOLO11s + ByteTrack so the"
    echo "        comparison is apples-to-apples.)"
    exit 2
fi

# --- 3. Run ------------------------------------------------------------------
echo "==> Running pipeline on ${INPUT_VIDEO}"
exec python3 scripts/deepstream_mot.py
