# =============================================================================
# Web Code_Aster — FastAPI backend + Celery worker image
# =============================================================================
# Base: NVIDIA CUDA 12.2 runtime on Ubuntu 22.04 (GPU-capable when used with
# docker-compose.gpu.yml + NVIDIA Container Toolkit on the host).
#
# System libraries: HDF5 and MED (libmedc) for mesh / result I/O used with h5py
# and SALOME MED workflows. If `libmedc-dev` is unavailable in your mirror,
# install MED from source or use a custom base image and adjust apt packages.
#
# Build:
#   docker build -f docker/backend.Dockerfile -t codeaster-backend .

FROM nvidia/cuda:12.2.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Python 3.11, native deps, and healthcheck client
RUN apt-get update \
  && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    python3.11 \
    python3.11-dev \
    python3.11-venv \
    python3-pip \
    build-essential \
    libpq-dev \
    libhdf5-serial-dev \
    libmedc-dev \
  && rm -rf /var/lib/apt/lists/* \
  && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
  && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
  && python3.11 -m pip install --upgrade pip setuptools wheel

WORKDIR /app

# Install Python dependencies first for better layer caching
COPY backend/requirements.txt /app/requirements.txt
RUN python3.11 -m pip install --no-cache-dir -r /app/requirements.txt

# Application source (PYTHONPATH is /app so `config`, `api`, etc. resolve)
COPY backend/ /app/

ENV PYTHONPATH=/app

# Default API process (override in Compose for Celery workers)
EXPOSE 8000

# Adjust module path if your ASGI app lives elsewhere (e.g. `main:app` at repo root)
CMD ["python3.11", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
