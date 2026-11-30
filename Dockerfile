# Multi-stage Dockerfile for ClinSearch
#
# The codebase requires Python 3.14 (PEP 758 exception syntax, deferred annotations),
# so both stages use the 3.14 base image.
#
# Build args:
#   TORCH_INDEX_URL  Wheel index for torch. Defaults to the CPU-only index so the image does not
#                    pull ~3 GB of CUDA/NVIDIA libraries that a CPU host never uses.
#   PRELOAD_MODELS   1 (default) bakes the MedCPT query encoder + cross-encoder into the image so
#                    the first search does not stall on a ~900 MB download. 0 skips it.
#   PRELOAD_GENERATOR 1 also bakes Qwen2.5-1.5B-Instruct (~3 GB) for real answer mode.

# Stage 1: Build virtual environment with uv
FROM python:3.14-slim-bookworm AS builder

# Install uv from PyPI (pinned) so the build only needs PyPI and the torch index
RUN pip install --no-cache-dir uv==0.11.32

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./

# Install the locked production dependencies, swapping the CUDA torch build for the
# CPU build: export the lock, drop torch and its GPU-only dependencies, install the rest
# at their locked versions, then install the same torch version from the CPU index.
RUN uv venv /app/.venv && \
    uv export --frozen --no-dev --no-emit-project --no-hashes -o /tmp/requirements.txt && \
    grep -vE '^(torch|triton|nvidia-|cuda-)' /tmp/requirements.txt > /tmp/requirements-cpu.txt && \
    TORCH_VERSION="$(grep -E '^torch==' /tmp/requirements.txt | sed -E 's/^torch==([^ ;]+).*/\1/')" && \
    uv pip install --python /app/.venv -r /tmp/requirements-cpu.txt && \
    uv pip install --python /app/.venv --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}"

COPY src/ ./src/
RUN uv pip install --python /app/.venv --no-deps .

# Optionally bake pinned model weights into a cache directory copied into the runtime stage.
ARG PRELOAD_MODELS=1
ARG PRELOAD_GENERATOR=0
ENV HF_HOME=/app/.cache/huggingface
COPY docker/preload_models.py ./docker/preload_models.py
RUN mkdir -p "${HF_HOME}" && \
    if [ "${PRELOAD_MODELS}" = "1" ]; then \
        if [ "${PRELOAD_GENERATOR}" = "1" ]; then EXTRA="--with-generator"; else EXTRA=""; fi; \
        /app/.venv/bin/python docker/preload_models.py ${EXTRA}; \
    fi

# Stage 2: Runtime environment
FROM python:3.14-slim-bookworm AS runner

# Create unprivileged system group and user (UID 1000 matches Hugging Face Spaces' runtime user)
RUN groupadd -g 1000 appuser && \
    useradd -u 1000 -g appuser -s /bin/sh -m appuser

WORKDIR /app

COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --from=builder --chown=appuser:appuser /app/.cache/huggingface /app/.cache/huggingface
COPY --chown=appuser:appuser docker/entrypoint.sh ./docker/entrypoint.sh

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME="/app/.cache/huggingface" \
    CLINSEARCH_ENV="production" \
    CLINSEARCH_DATA_DIR="/app/data" \
    CLINSEARCH_CORPUS_DIR="/app/data/corpus" \
    CLINSEARCH_INDEX_DIR="/app/data/indexes" \
    CLINSEARCH_DEFAULT_INDEX_ID="demo_v1" \
    CLINSEARCH_SERVER_HOST="0.0.0.0" \
    CLINSEARCH_GENERATION_MODE="mock" \
    CLINSEARCH_DEVICE="cpu" \
    CLINSEARCH_WARMUP="all"

RUN chmod +x /app/docker/entrypoint.sh && \
    mkdir -p /app/data && \
    chown -R appuser:appuser /app/data

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.environ.get('PORT') or os.environ.get('CLINSEARCH_SERVER_PORT') or '8000'; urllib.request.urlopen(f'http://localhost:{port}/health')"

ENTRYPOINT ["/app/docker/entrypoint.sh"]

CMD ["clinsearch", "serve", "--host", "0.0.0.0"]
