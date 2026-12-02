#!/usr/bin/env bash
# 对外部署启动脚本：绑定 0.0.0.0（所有网卡）并启用 API Key 鉴权。
#
# 用法：
#   export HYPER_ENGINE_API_KEY=$(openssl rand -hex 16)   # 首次生成并妥善保存
#   bash scripts/serve_public.sh
#
# 可覆盖的环境变量：
#   HYPER_ENGINE_PORT       监听端口（默认 21121）
#   HYPERENGINE_DATA_ROOT   数据根目录（默认 ./data）
#   HYPER_ENGINE_API_KEY    访问令牌（强烈建议设置）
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
