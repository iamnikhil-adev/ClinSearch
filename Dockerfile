# Multi-stage Dockerfile for ClinSearch
# Stage 1: Build virtual environment with uv
FROM python:3.13-slim-bookworm AS builder

# Install uv binary from official distribution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /app

# Copy dependency definition files first for optimal layer caching
COPY pyproject.toml uv.lock README.md ./

# Create virtual environment and install production dependencies only (no dev extras)
RUN uv venv /app/.venv && \
    uv sync --frozen --no-dev --no-install-project

# Stage 2: Runtime environment
FROM python:3.13-slim-bookworm AS runner

# Create unprivileged system group and user
RUN groupadd -g 10001 appuser && \
    useradd -u 10001 -g appuser -s /bin/sh -m appuser

WORKDIR /app

# Copy isolated virtual environment from builder stage
COPY --from=builder /app/.venv /app/.venv

# Copy application source code and packaging configuration
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY docker/entrypoint.sh ./docker/entrypoint.sh

# Install application package into the virtual environment without dev dependencies
RUN /app/.venv/bin/pip install --no-deps -e . && \
    chmod +x /app/docker/entrypoint.sh

# Set required runtime environment variables
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME="/app/.cache/huggingface" \
    CLINSEARCH_DATA_DIR="/app/data" \
    CLINSEARCH_CORPUS_DIR="/app/data/corpus" \
    CLINSEARCH_INDEX_DIR="/app/data/indexes" \
    CLINSEARCH_DEFAULT_INDEX_ID="demo_v1" \
    CLINSEARCH_SERVER_HOST="0.0.0.0" \
    CLINSEARCH_GENERATION_MODE="mock"

# Prepare persistent data and model cache directories with unprivileged ownership
RUN mkdir -p /app/data /app/.cache/huggingface && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

VOLUME ["/app/data", "/app/.cache/huggingface"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.environ.get('PORT') or os.environ.get('CLINSEARCH_SERVER_PORT') or '8000'; urllib.request.urlopen(f'http://localhost:{port}/health')"

ENTRYPOINT ["/app/docker/entrypoint.sh"]

CMD ["clinsearch", "serve", "--host", "0.0.0.0"]
