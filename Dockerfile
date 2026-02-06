# CUDA-enabled PyTorch runtime (avoids accidentally installing CPU-only torch)
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/.cache \
    TRANSFORMERS_CACHE=/models/.cache \
    SENTENCE_TRANSFORMERS_HOME=/models/.cache \
    TOKENIZERS_PARALLELISM=false \
    PYTHONPATH=/app/src:/app

WORKDIR /app

# System deps that frequently matter for python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install python requirements first for build caching
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/requirements.txt

# Copy project code
COPY . /app

# Default: show help (overridden by docker-compose)
CMD ["python", "-m", "src.eval.run", "--help"]



