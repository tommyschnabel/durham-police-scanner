# Multi-stage build for smaller image
# Use CUDA-enabled base image for GPU support (can also run on CPU)
FROM nvidia/cuda:13.3.0-devel-ubuntu24.04 AS builder

# Install Python and build dependencies
# 24.04 (python3.12) rather than 22.04 (python3.11): numpy 2.5 requires 3.12+.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3-pip \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Final stage - CUDA runtime for GPU support
FROM nvidia/cuda:13.3.0-runtime-ubuntu24.04

# Install Python and runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3-pip \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.12 /usr/bin/python

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy application code
COPY *.py ./
COPY templates/ ./templates/

# Create directory for transcripts
RUN mkdir -p /app/transcripts /home/ubuntu/.cache \
    && chown ubuntu:ubuntu /app/transcripts /home/ubuntu/.cache

# Run as the base image's unprivileged `ubuntu` user (uid 1000). Models are
# cached under its home, so mount the cache at /home/ubuntu/.cache.
USER ubuntu
ENV HOME=/home/ubuntu

# Expose port
EXPOSE 8000

# Health check - give more time for model download on first run
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/status')" || exit 1

# Run the application directly with uvicorn
# Using 0.0.0.0 explicitly and workers=1 for the transcription worker to function correctly
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--access-log"]
