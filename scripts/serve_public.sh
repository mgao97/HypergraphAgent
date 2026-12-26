#!/usr/bin/env bash
# External deployment launcher: binds to 0.0.0.0 (all interfaces) and enables API key authentication.
#
# Usage:
#   export HYPER_ENGINE_API_KEY=$(openssl rand -hex 16)   # generate once and save it securely
#   bash scripts/serve_public.sh
#
# Overridable environment variables:
#   HYPER_ENGINE_PORT       listening port (default 21121)
#   HYPERENGINE_DATA_ROOT   data root directory (default ./data)
#   HYPER_ENGINE_API_KEY    access token (strongly recommended)
set -euo pipefail

export HYPER_ENGINE_HOST="${HYPER_ENGINE_HOST:-0.0.0.0}"
export HYPER_ENGINE_PORT="${HYPER_ENGINE_PORT:-21121}"

if [[ -z "${HYPER_ENGINE_API_KEY:-}" ]]; then
  echo "[警告] 未设置 HYPER_ENGINE_API_KEY：接口将无鉴权，对外暴露风险极高。"
  echo "       建议先执行： export HYPER_ENGINE_API_KEY=\$(openssl rand -hex 16)"
  echo
fi

echo "引擎监听   http://${HYPER_ENGINE_HOST}:${HYPER_ENGINE_PORT}"
echo "数据根目录 ${HYPERAGENT_DATA_ROOT:-./data}"
if [[ -n "${HYPER_ENGINE_API_KEY:-}" ]]; then
  echo "鉴权       已启用（客户端需携带 X-API-Key 头）"
else
  echo "鉴权       未启用"
fi
echo

exec python -m hyper_engine api
