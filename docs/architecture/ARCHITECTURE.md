# 架构说明（开发者视角）

本文说明 HypergraphAgent 的三层结构、关键机制、数据模型与设计边界，最后一节给出一条请求从 Agent 到引擎的完整路径。

## 1. 分层与依赖

```
agent_runtime  ──HTTP / EngineClient──▶  hyper_engine (+ hyper_ml)
mcp_service    ──HTTP / EngineClient──▶  hyper_engine
   (Agent CLI)      (MCP stdio)            (超图引擎: 数据+算法+ML)
```

`agent_runtime` 与 `mcp_service` 各自经 HTTP（`EngineClient`）调用 `hyper_engine`。上层不反向依赖引擎内部实现。

## 2. 关键机制

**(a) 工具目录单一真相源（tool catalog SSOT）**
每个工具是一条 dict：`{name, description, inputSchema(JSON Schema), category}`。
MCP 注册、Agent 工具声明、引擎分发**都从这一处读取**，杜绝多副本漂移。
新增工具 = 实现算法 + 追加一条规格 + 声明读写资源，三条通道自动生效。

**(b) 动态 MCP 注册**
`mcp_service/bridge.py` 用 `inspect.Signature` 为每条规格生成“带真实参数名”的 handler，同时把 catalog 的 JSON Schema 作为 MCP 工具声明下发。上层无需硬编码任何工具。

**(c) 异步作业 + 进度**
长耗时任务（训练）经 `job_manager` 包成异步作业，状态与进度写 SQLite（WAL + 游标分页）。上层轮询作业状态、按 `after_seq` 拉取进度增量。

**(d) Agent 双协议**
`agent_runtime` 支持 `native`（function calling）与 `text`（`<tool_call>` / `<answer>` 文本协议）两种工具模式，由 `--mode` 或 `HYPER_AGENT_TOOL_MODE` 选择。

## 3. 数据模型、算法与机器学习

| 维度 | 实现 |
| --- | --- |
| 数据模型 | **超图**：关联矩阵 COO `hyperedge_index[2, nnz]`（`hypergraph_data.py`） |
| 分析算法 | 超图原生：节点度、超边基数、s-连通、团/星展开、超图 PageRank、Jaccard 相似度 |
| 机器学习 | **超图神经网络**：HGNN / HyperGCN / HNHN / UniGNN（`hyper_ml/operators.py`） |

## 4. 设计边界（本地优先）

- **无 BFF、无前端**：没有独立的前端与 BFF 进程，Agent 直接经引擎 HTTP 访问。
- **无外部图数据库 / 无 Docker 强依赖**：默认文件存储（`HYPER_STORAGE_BACKEND=file`），
  一个 Python 进程跑通引擎；MCP 只需 `httpx` + `mcp`，Agent 在此基础上再加 `openai`。
- **记忆只到会话窗口**：`ConversationMemory`（内存 + 可选单文件落盘），不提供长期记忆、用户画像与技能子系统。
- **模型网关只做非流式 `complete`**：OpenAI 兼容 Chat Completions 的最小封装。

## 5. 关键文件索引

| 关注点 | 文件 |
| --- | --- |
| 超图数据容器（只读） | [hypergraph_data.py](../../hyper_engine/hypergraph_data.py) |
| 序列化格式 `hypergraph_data.v1` | [io.py](../../hyper_engine/io.py)、[codec.py](../../hyper_engine/codec.py) |
| 纯函数结构层 | [hypergraph_structure.py](../../hyper_engine/hypergraph_structure.py) |
| 经典算法分发 | [compute.py](../../hyper_engine/compute.py) |
| 工具目录 SSOT | [tool_catalog.py](../../hyper_engine/tool_catalog.py) |
| 服务层（会话/数据集/作业编排） | [service.py](../../hyper_engine/service.py) |
| HTTP 路由 | [app.py](../../hyper_engine/app.py) |
| HGNN 算子 | [operators.py](../../hyper_ml/operators.py) |
| HGNN 前向/反向 + Adam | [model.py](../../hyper_ml/model.py) |
| 训练 / 推理 | [trainer.py](../../hyper_ml/trainer.py)、[infer.py](../../hyper_ml/infer.py) |
| MCP 动态注册 | [bridge.py](../../mcp_service/bridge.py) |
| 唯一出站 HTTP 通道 | [client.py](../../mcp_service/client.py) |
| Agent 循环 | [agent.py](../../agent_runtime/agent.py) |
| Agent 工具桥 | [tool_bridge.py](../../agent_runtime/tool_bridge.py) |

## 6. 一次请求的完整路径（含异步）

```
Agent.run(query)
  └─ gateway.complete(messages, tools=openai_tools())
       └─ tool_call: train_hypergraph_model
            └─ ToolBridge.execute → EngineClient.execute_tool
                 └─ POST /sessions/{sid}/tools/train_hypergraph_model
                      └─ service.train_model → job_manager.submit(...)  → {async, job_id}
                 └─ EngineClient 自动 wait_job 轮询到 {status: done, result: {...metrics}}
       └─ 结果回灌 → 模型给出最终答案
```
