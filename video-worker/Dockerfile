FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip python3.10-venv ffmpeg git wget \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy trained RT-DETR sign detector (~172MB)
COPY sign_detector_final/ /models/sign_detector/
RUN test $(stat -c%s /models/sign_detector/model.safetensors) -gt 1000000 \
    || (echo "ERROR: LFS pointer copied instead of weights — run 'git lfs pull' first" && exit 1)

# Application code
COPY handler.py .
COPY pipeline.py .
COPY r2_client.py .

ENV HF_HOME=/runpod-volume/huggingface
ENV FORCE_QWENVL_VIDEO_READER=decord
ENV SIGN_MODEL_DIR=/models/sign_detector

CMD ["python", "handler.py"]