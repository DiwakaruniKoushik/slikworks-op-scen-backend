# ============================================================
# SLIKWORKS Stage 1 — RunPod Serverless Video Worker
# Option B: Model baked into image (~20GB), no network volume needed
# ============================================================

# ── Layer 1: CUDA base ──
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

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

# ── Layer 4: Download model weights (changes only on model upgrade) ──
# This layer is ~16GB but gets cached by Docker. Rebuilds only when
# you change MODEL_ID. Code changes in Layer 5 don't re-download.
ENV HF_HOME=/app/hf_cache
RUN python -c "\
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor; \
print('Downloading Qwen3-VL-8B-Instruct...'); \
Qwen3VLForConditionalGeneration.from_pretrained('Qwen/Qwen3-VL-8B-Instruct', torch_dtype='auto'); \
AutoProcessor.from_pretrained('Qwen/Qwen3-VL-8B-Instruct'); \
print('Model downloaded successfully')"

# ── Layer 5: Application code (changes frequently — fast rebuild) ──
COPY handler.py .
COPY pipeline.py .
COPY r2_client.py .

# ── Environment defaults ──
ENV FORCE_QWENVL_VIDEO_READER=decord

# ── Entry point ──
CMD ["python", "handler.py"]