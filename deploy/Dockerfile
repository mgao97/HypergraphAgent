# syntax=docker/dockerfile:1
#
# HyperAgent Engine container image (multi-stage build).
#
# Build context = project root (HyperAgent/). Build it as follows:
#   docker build -f deploy/Dockerfile -t hyperagent-engine:0.1.0 .
# Or use Compose (see deploy/docker-compose.yml).
#
# Key design points:
#   - Dependencies are installed in a dedicated venv; the runtime image has no compiler toolchain;
#   - Runs as non-root (uid 10001) with least privilege;
#   - All data is stored under /data (a mounted volume); the image is read-only;
#   - Tokens and other secrets are always injected through the runtime environment and never written into the image.

# ── Build stage: install dependencies ───────────────────────────────
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /build
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt


# ── Runtime stage: minimal, non-root ────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    HYPERAGENT_DATA_ROOT=/data \
    HYPER_ENGINE_HOST=0.0.0.0 \
    HYPER_ENGINE_PORT=21121

COPY --from=builder /opt/venv /opt/venv

# Non-root user + data directory ownership
RUN groupadd --system --gid 10001 hyper \
    && useradd --system --uid 10001 --gid hyper --no-create-home --shell /usr/sbin/nologin hyper \
    && mkdir -p /app /data \
    && chown -R hyper:hyper /app /data

WORKDIR /app
COPY --chown=hyper:hyper hyper_engine ./hyper_engine
COPY --chown=hyper:hyper hyper_ml ./hyper_ml
COPY --chown=hyper:hyper mcp_service ./mcp_service
COPY --chown=hyper:hyper agent_runtime ./agent_runtime

USER hyper
EXPOSE 21121

# /health is exempt from authentication and can be used directly for liveness probes
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:21121/health',timeout=4).status==200 else 1)"

CMD ["python", "-m", "hyper_engine", "api"]
