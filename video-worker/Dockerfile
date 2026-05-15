# ============================================================
# SLIKWORKS Stage 1 — RunPod Serverless Video Worker
# Lightweight image (~4GB), model cached on RunPod network volume
# ============================================================

# FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ── System dependencies ──
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-venv \
    ffmpeg \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3

# ── Python dependencies ──
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── Application code ──
COPY handler.py .
COPY pipeline.py .
COPY r2_client.py .

# ── Environment defaults ──
ENV HF_HOME=/runpod-volume/huggingface
ENV FORCE_QWENVL_VIDEO_READER=decord

CMD ["python", "handler.py"]