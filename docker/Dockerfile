# =============================================================================
# DeepStream MOT PoC - Dockerfile
# -----------------------------------------------------------------------------
# We start from NVIDIA's official DeepStream 8.x container. This image already
# ships:
#   - DeepStream SDK (nvinfer, nvtracker, nvdsosd, nvstreammux, ...)
#   - TensorRT (used automatically by nvinfer to build/run the detector engine)
#   - CUDA / cuDNN
#   - GStreamer + the NVIDIA GStreamer plugins
#
# We only add the DeepStream *Python* bindings (pyds) so we can run a small,
# self-contained Python application that gives us full control over the track
# metadata (needed to produce tracks.json / statistics.json).
#
# The "-triton-multiarch" flavour is chosen because it is the fully featured
# runtime image published on NGC and works on both x86_64 dGPU and Jetson.
# =============================================================================

ARG DS_IMAGE=nvcr.io/nvidia/deepstream:8.0-triton-multiarch
FROM ${DS_IMAGE}

# pyds wheel that matches the DeepStream version above. It is published on the
# deepstream_python_apps GitHub releases page. Overridable at build time in case
# NVIDIA re-tags the release:
#   docker build --build-arg PYDS_WHEEL_URL=... .
ARG PYDS_WHEEL_URL=https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/download/v1.2.0/pyds-1.2.0-cp310-cp310-linux_x86_64.whl

ENV DEBIAN_FRONTEND=noninteractive
ENV DS_ROOT=/opt/nvidia/deepstream/deepstream

# ---------------------------------------------------------------------------
# System + Python deps needed by the GStreamer Python bindings and pyds.
# python3-gi / gir1.2-gst* provide the GObject-introspection bindings that let
# Python drive the GStreamer pipeline. curl/wget are used by the model
# downloader script.
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        python3-gi \
        python3-gst-1.0 \
        gir1.2-gst-rtsp-server-1.0 \
        libgstreamer1.0-0 \
        gstreamer1.0-plugins-good \
        gstreamer1.0-plugins-bad \
        libgstrtspserver-1.0-0 \
        wget \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# DeepStream ships an install helper that pulls a few extra runtime libraries
# (e.g. librdkafka, extra codec libs) that some plugins need. Running it makes
# the container behave like a fully provisioned DeepStream install.
# It is best-effort: if the script is absent in a given tag we don't fail.
# ---------------------------------------------------------------------------
RUN cd ${DS_ROOT} && \
    (./user_additional_install.sh || true)

# ---------------------------------------------------------------------------
# Python packages:
#   - pyds       : DeepStream Python bindings (metadata access)
#   - numpy      : bbox / IoU math used to compute statistics
# ---------------------------------------------------------------------------
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir numpy && \
    python3 -m pip install --no-cache-dir "${PYDS_WHEEL_URL}"

WORKDIR /workspace
COPY . /workspace

# Make helper scripts executable.
RUN chmod +x /workspace/scripts/*.sh || true

# The container, by default, downloads the detector (if missing) and runs the
# pipeline. Everything is parameterised through environment variables so
# docker-compose can override input/output paths.
ENTRYPOINT ["/workspace/scripts/entrypoint.sh"]
