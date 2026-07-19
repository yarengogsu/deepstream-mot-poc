#!/usr/bin/env bash
# =============================================================================
# download_models.sh
# -----------------------------------------------------------------------------
# Fetches the NVIDIA PeopleNet detector (and, optionally, the ReID model) from
# NGC and normalises the filenames so the DeepStream configs always match,
# regardless of how NVIDIA versions the files on NGC.
#
# PeopleNet is a public model on NGC, so no login/API key is required - a plain
# HTTPS download works.
#
# Usage:
#   ./scripts/download_models.sh              # PeopleNet detector only
#   ./scripts/download_models.sh --with-reid  # also fetch the deep ReID model
#
# The script is idempotent: if the target file already exists it is skipped, so
# re-running (or running offline after a first successful fetch) is cheap.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODELS_DIR="${PROJECT_DIR}/models"
PEOPLENET_DIR="${MODELS_DIR}/peoplenet"
REID_DIR="${MODELS_DIR}/reid"

WITH_REID=0
[[ "${1:-}" == "--with-reid" ]] && WITH_REID=1

mkdir -p "${PEOPLENET_DIR}" "${REID_DIR}"

# ---------------------------------------------------------------------------
# Helper: try a list of URLs, save the first that succeeds to $OUT.
# ---------------------------------------------------------------------------
download_first() {
    local out="$1"; shift
    if [[ -s "${out}" ]]; then
        echo "  [skip] $(basename "${out}") already present"
        return 0
    fi
    local url
    for url in "$@"; do
        echo "  [try ] ${url}"
        if wget -q --show-progress -O "${out}.part" "${url}"; then
            mv "${out}.part" "${out}"
            echo "  [ok  ] -> ${out}"
            return 0
        fi
        rm -f "${out}.part"
    done
    return 1
}

echo "==> PeopleNet detector"
# NGC public model registry. PeopleNet is published in several versions; we try
# the ONNX-bearing ones in preference order and normalise to a single filename.
NGC="https://api.ngc.nvidia.com/v2/models/nvidia/tao/peoplenet/versions"
if ! download_first "${PEOPLENET_DIR}/resnet34_peoplenet.onnx" \
        "${NGC}/deployable_onnx_v2.6.3/files/resnet34_peoplenet.onnx" \
        "${NGC}/deployable_onnx_v2.6.2/files/resnet34_peoplenet.onnx" \
        "${NGC}/deployable_quantized_onnx_v2.6.3/files/resnet34_peoplenet_int8.onnx" \
        "${NGC}/pruned_v2.3.4/files/resnet34_peoplenet.onnx" ; then
    cat >&2 <<'EOF'

  [ERROR] Could not download the PeopleNet ONNX model automatically.
          This usually means outbound network access to NGC is blocked.

          Fix it manually (once):
            1. Go to https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/peoplenet
            2. Download the ONNX deployable model.
            3. Place it at:  models/peoplenet/resnet34_peoplenet.onnx

EOF
    exit 1
fi

# INT8 calibration table (optional - only needed if you switch the detector to
# network-mode=1 INT8 in the pgie config). Best-effort; failure is non-fatal.
download_first "${PEOPLENET_DIR}/resnet34_peoplenet_int8.txt" \
    "${NGC}/deployable_quantized_v2.6.1/files/resnet34_peoplenet_int8.txt" \
    "${NGC}/deployable_quantized_v2.6.3/files/resnet34_peoplenet_int8.txt" \
    || echo "  [warn] INT8 calibration table not fetched (only needed for INT8 mode)"

# Labels: ship our own copy so the config never depends on NGC's file layout.
cp -f "${PROJECT_DIR}/configs/labels_peoplenet.txt" "${PEOPLENET_DIR}/labels.txt"
echo "  [ok  ] labels -> ${PEOPLENET_DIR}/labels.txt"

if [[ "${WITH_REID}" -eq 1 ]]; then
    echo "==> Deep ReID model (resnet50 / Market-1501)"
    RNGC="https://api.ngc.nvidia.com/v2/models/nvidia/tao/reidentificationnet/versions"
    if ! download_first "${REID_DIR}/resnet50_market1501.onnx" \
            "${RNGC}/deployable_v1.2/files/resnet50_market1501_aicity156.onnx" \
            "${RNGC}/deployable_v1.0/files/resnet50_market1501.onnx" ; then
        echo "  [warn] ReID model not fetched. Leave the ReID block in the tracker" >&2
        echo "         config commented out, or place the model manually." >&2
    fi
fi

echo "==> Done. Model files:"
ls -lh "${PEOPLENET_DIR}" "${REID_DIR}" 2>/dev/null || true
