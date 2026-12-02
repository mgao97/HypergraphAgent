# syntax=docker/dockerfile:1
#
# HyperAgent Engine 容器镜像（多阶段构建）。
#
# 构建上下文 = 项目根目录（HyperAgent/）。请这样构建：
#   docker build -f deploy/Dockerfile -t hyperagent-engine:0.1.0 .
# 或用 compose（见 deploy/docker-compose.yml）。
#
# 设计要点：
#   - 依赖装进独立 venv，运行镜像不含编译工具链；
#   - 以非 root（uid 10001）运行，最小权限；
#   - 数据统一落在 /data（挂载卷），镜像只读；
#   - 令牌等机密一律由运行时环境注入，绝不写入镜像。

# ── 构建阶段：安装依赖 ──────────────────────────────────────────────
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /build
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt


# ── 运行阶段：最小、非 root ─────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:${PATH}" \
    HYPERAGENT_DATA_ROOT=/data \
    HYPER_ENGINE_HOST=0.0.0.0 \
    HYPER_ENGINE_PORT=21121

COPY --from=builder /opt/venv /opt/venv

# 非 root 用户 + 数据目录属主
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

# /health 已豁免鉴权，可直接用于探活
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:21121/health',timeout=4).status==200 else 1)"

CMD ["python", "-m", "hyper_engine", "api"]
