FROM python:3.11-slim

# System dependencies: esmini runtime + Xvfb + X11 libs
RUN apt-get update && apt-get install -y \
    xvfb \
    libgl1 \
    libglib2.0-0 \
    libx11-6 \
    libxext6 \
    libxrender1 \
    wget \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Download esmini Linux binary from GitHub releases
ARG ESMINI_VERSION=2.38.4
RUN wget -q https://github.com/esmini/esmini/releases/download/v${ESMINI_VERSION}/esmini-demo_Linux.zip \
    && unzip esmini-demo_Linux.zip -d /opt/esmini \
    && rm esmini-demo_Linux.zip \
    && chmod +x /opt/esmini/bin/esmini

ENV ESMINI_PATH=/opt/esmini

# Python deps
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Start Xvfb in background, then run the web server
# For worker process, see Procfile
CMD Xvfb :99 -screen 0 1280x720x24 & \
    export DISPLAY=:99 && \
    uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-5005}
