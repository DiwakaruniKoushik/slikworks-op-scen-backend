# ============================================================
# SLIKWORKS Stage 1 — RunPod Serverless Video Worker
# Option A: Lightweight image (~3GB), model cached on network volume
# ============================================================

# ── Layer 1: CUDA base ──
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04
 
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
 
# ── Layer 2: System dependencies (rarely changes) ──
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
 
# ── Layer 3: Python dependencies (changes infrequently) ──
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt
 
# ── Layer 4: Application code (changes frequently — fast rebuild) ──
COPY handler.py .
COPY pipeline.py .
COPY r2_client.py .
 
# ── Environment defaults ──
# HF_HOME points to the RunPod network volume so model downloads persist
# across workers and container restarts. Override via RunPod env vars if needed.
ENV HF_HOME=/runpod-volume/huggingface
ENV FORCE_QWENVL_VIDEO_READER=decord
 
# ── Entry point ──
CMD ["python", "handler.py"]
 