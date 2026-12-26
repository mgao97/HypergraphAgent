#!/usr/bin/env bash
# =============================================================================
# HypergraphAgent · Case Demo —— "Exploring a Small Co-authorship Hypergraph"
# -----------------------------------------------------------------------------
# Scenario: treat a small labeled hypergraph as a "paper collaboration network" and run a full exploratory analysis:
#   Load data → Structure overview → Find core nodes → Community detection → Hypergraph-native PageRank
#   → Train a hypergraph neural network for node classification → Inference → Inspect model artifacts
#
# Everything is done via the HTTP API + curl, demonstrating how to use the service.
#
# Usage:
#   bash scripts/case_demo.sh
#   Engine URL/token can be overridden:
#   HYPER_ENGINE_URL=http://127.0.0.1:21121 HYPER_ENGINE_API_KEY=xxx bash scripts/case_demo.sh
# =============================================================================
set -u

BASE="${HYPER_ENGINE_URL:-http://127.0.0.1:21121}"
# If no token is explicitly provided, try reading it from .env in the repository root (external deployments typically inject it via environment variables)
if [ -z "${HYPER_ENGINE_API_KEY:-}" ] && [ -f "$(dirname "$0")/../.env" ]; then
  HYPER_ENGINE_API_KEY="$(grep -E '^HYPER_ENGINE_API_KEY=' "$(dirname "$0")/../.env" | cut -d= -f2-)"
fi
TOKEN="${HYPER_ENGINE_API_KEY:-}"

PY="$(command -v python3 || command -v python)"

echo "引擎: $BASE"
[ -n "$TOKEN" ] && echo "令牌: ${TOKEN:0:8}…（已加载）" || echo "令牌: （未设置，仅当引擎关闭鉴权时可用）"

# ── Helpers ──────────────────────────────────────────────────────────────────
api() { # api METHOD PATH [JSON_BODY]
  local method="$1" path="$2" body="${3:-}"
  if [ -n "$body" ]; then
    curl -sS -X "$method" "$BASE$path" \
      -H "X-API-Key: $TOKEN" -H "Content-Type: application/json" -d "$body"
  else
    curl -sS -X "$method" "$BASE$path" -H "X-API-Key: $TOKEN"
  fi
}
pp() { "$PY" -m json.tool --no-ensure-ascii 2>/dev/null || cat; }
step() { printf '\n\033[1;36m── %s\033[0m\n' "$1"; }
# Extract a value from stdin JSON using an expression; any parse or key lookup failure returns NONE instead of raising
jq_get() {
  "$PY" -c '
import sys, json
try:
    d = json.load(sys.stdin)
    v = eval("d" + sys.argv[1])
    print("NONE" if v is None else v)
except Exception:
    print("NONE")
' "$1"
}

# ── 0. Health check ──────────────────────────────────────────────────────────
step "0. 健康检查"
api GET /health | pp || { echo "无法连接引擎，请先启动：python -m hyper_engine api"; exit 1; }

# ── 1. Create a session (all tool calls share its hypergraph state) ──────────
SID="case-$(date +%s)"
step "1. 建立会话  session_id=$SID"
created=$(api POST "/sessions/$SID?name=case-demo")
if ! printf '%s' "$created" | grep -q '"success": *true'; then
  echo "会话创建失败，引擎返回："
  printf '%s\n' "$created" | pp
  echo "（若引擎启用了鉴权，请确认 HYPER_ENGINE_API_KEY 与服务器一致）"
  exit 1
fi
echo "会话已创建。"

# Unified entry point for tool calls in this session: tool <tool_name> [JSON arguments]
tool() {
  local name="$1" args="${2:-}"
  [ -z "$args" ] && args="{}"
  api POST "/sessions/$SID/tools/$name" "{\"arguments\": $args}" | pp
}

# ── 2. Load built-in dataset (3 labeled node classes for node classification) ─
step "2. 加载数据集 hypergraph-small"
tool load_dataset '{"dataset_id":"hypergraph-small","scope":"global"}'

# ── 3. Structure overview ────────────────────────────────────────────────────
step "3. 超图结构概览（节点数/超边数/稠密度/度分布…）"
tool get_hypergraph_info

# ── 4. Core nodes: top 5 by node degree ─────────────────────────────────────
step "4. 度数最高的 5 个节点（谁连接最多超边）"
tool compute_node_degrees '{"top_k":5}'

# ── 5. Community detection ───────────────────────────────────────────────────
step "5. 社群检测（Louvain，看模块度与各社群规模）"
tool detect_communities '{"algorithm":"louvain"}'

# ── 6. Hypergraph-native PageRank (direct random walk, no graph projection) ─
step "6. 超图原生 PageRank top5"
tool compute_hypergraph_pagerank '{"damping":0.85,"top_k":5}'

# ── 7. Train HGNN for node classification (async job; polled below to a terminal state) ─
step "7. 训练超图神经网络（hgnn, 20 epochs）… 后台异步执行，脚本自动轮询"
train=$(api POST "/sessions/$SID/tools/train_hypergraph_model" \
  '{"arguments":{"model":"hgnn","epochs":20,"hidden":16}}')
JOB=$(printf '%s' "$train" | jq_get "['job_id']")
if [ "$JOB" = "NONE" ] || [ -z "$JOB" ]; then
  echo "提交训练失败，引擎返回："
  printf '%s\n' "$train" | pp
  JOB=""
else
  echo "已提交作业 job_id=$JOB，轮询中…"
fi
waited=0
payload="{}"
while [ -n "$JOB" ]; do
  payload=$(api GET "/sessions/$SID/jobs/$JOB")
  status=$(printf '%s' "$payload" | jq_get "['job']['status']")
  if [ "$status" = "NONE" ]; then
    echo "  无法获取作业状态，原始响应："
    printf '%s\n' "$payload" | pp
    break
  fi
  printf '  状态: %s\r' "$status"
  case "$status" in
    done|failed|cancelled) break ;;
  esac
  waited=$((waited + 1))
  if [ "$waited" -ge 300 ]; then echo; echo "  等待超时，放弃。"; break; fi
  sleep 1
done
echo
[ "$JOB" != "" ] && printf '%s\n' "$payload" | pp
MODEL_ID=$(printf '%s' "$payload" | jq_get "['job']['result']['model_id']")

# ── 8. Inference with the newly trained model ───────────────────────────────
if [ -n "$MODEL_ID" ] && [ "$MODEL_ID" != "NONE" ]; then
  step "8. 推理：用模型 $MODEL_ID 预测节点类别（top5）"
  tool infer_hypergraph_model "{\"model_id\":\"$MODEL_ID\",\"top_k\":5}"
else
  echo "[跳过] 未拿到 model_id，训练可能失败。"
fi

# ── 9. Model artifact management ────────────────────────────────────────────
step "9. 已保存的模型列表"
tool list_models

echo
echo "✅ Case 演示结束。想换成自己的数据，把第 2 步换成："
echo "   tool load_hypergraph '{\"hyperedge_text\":\"A B C\\nB C D\\nC D E\"}'"
