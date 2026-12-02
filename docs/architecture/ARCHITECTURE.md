# 架构说明（开发者视角）

本文分两部分：
1. **iGraph 的框架梳理**——我们复刻的结构基线；
2. **HyperAgent 的落地取舍**——超图场景下如何精简与替换。

---

## 第一部分：iGraph 框架梳理

iGraph 是一个"图谱数据 + 智能体"平台。从开发者视角，它的核心是一条**严格单向的
分层调用链**，每层只依赖其下一层：

```
frontend(React) ──HTTP/SSE──▶ backend(BFF/FastAPI) ──▶ agent_runtime(AgentOS/Agno)
                                                          │  MCP(stdio/HTTP)
                                                          ▼
                                                     graph_engine(MCP)
                                                          │  HTTP
                                                          ▼
                                                 graph_data_service(引擎: 数据/算法/ML)
```

### 1. 分层职责

| 层 | 职责 | 代表目录 |
| --- | --- | --- |
| `frontend/` | 交互、可视化、会话状态、取消/恢复 | `frontend/src/*` |
| `backend/` | BFF：鉴权、用户/项目、会话编排、SSE、上传、数据集 API | `backend/*.py` |
| `agent_runtime/` | Agent 运行时（AgentOS）：会话/run、模型网关、记忆、技能、子智能体、审批 | `agent_runtime/**` |
| `graph_engine/` | MCP 服务：把图工具目录注册为 MCP 工具并转发；图构建（construction） | `graph_engine/mcp.py`、`tool_catalog.py` |
| `graph_data_service/` | 图数据引擎：数据容器、存储后端、经典算法、GNN（graph_ml）、大图、异步作业 | `graph_data_service/**` |

### 2. 三个关键机制

**(a) 工具目录单一真相源（tool catalog SSOT）**
每个工具是一条 dict：`{name, description, inputSchema(JSON Schema), category}`。
MCP 注册、Agent 工具声明、引擎分发**都从这一处读取**，杜绝多副本漂移。
新增工具 = 实现算法 + 追加一条规格 + 声明读写资源，三条通道自动生效。

**(b) 动态 MCP 注册**
`graph_engine/mcp.py` 用 `inspect.Signature` 为每条规格生成"带真实参数名"的 handler，
同时把 catalog 的 JSON Schema 作为 MCP 工具声明下发。上层无需硬编码任何工具。

**(c) 异步作业 + 进度**
长耗时任务（训练/大图分析）经 `job_manager` 包成异步作业，状态与进度写 SQLite
（WAL + 游标分页）。上层轮询作业状态、按 `after_seq` 拉取进度增量。

### 3. Agent 运行时的内部构件

- **协议驱动**：`native_fc_driver`（原生 function calling）与
  `text_protocol_driver`（`<tool_call>` / `<answer>` 文本协议）双通道，适配不同模型能力。
- **模型网关 `provider_gateway`**：统一 OpenAI 兼容调用、消息归一化、原始日志打点。
- **记忆 `memory/`**：短期会话记忆 + 长期 `file_provider` + 用户画像 + 安全过滤。
- **技能 `skills/` 与子智能体 `sub_agents/`**：可复用的提示词/流程资产、任务分解与工具选择。
- **上下文 `context/`**：token 计数、上下文压缩、驱动抽象。

---

## 第二部分：HyperAgent 的落地取舍

HyperAgent 保留 iGraph 的**分层骨架与三个关键机制**，但为超图场景做了三处关键替换，
并砍掉与本地优先无关的复杂度。

### 1. 保留的骨架

```
agent_runtime ──▶ mcp_service ──▶ hyper_engine
   (Agent)          (MCP 转发)      (超图引擎: 数据+算法+ML)
```

- 工具目录 SSOT：`hyper_engine/tool_catalog.py`（25 个工具，9 个分组）。
- 动态 MCP 注册：`mcp_service/bridge.py`（`inspect.Signature` 生成真实参数名）。
- 异步作业 + 进度：`hyper_engine/job_manager.py` + `job_progress.py`（SQLite WAL）。
- Agent 双协议：`agent_runtime` 的 `native` 与 `text` 两种工具模式。

### 2. 三处关键替换

| 维度 | iGraph | HyperAgent |
| --- | --- | --- |
| 数据模型 | 属性图（点/边/属性），后端可为 Neo4j/FalkorDB/Nebula | **超图**：关联矩阵 COO `hyperedge_index[2, nnz]`（`hypergraph_data.py`） |
| 分析算法 | 图算法（中心性/社群/路径）+ 属性图查询 | 超图原生：节点度、超边基数、s-连通、团/星展开、超图 PageRank、Jaccard 相似度 |
| 机器学习 | GNN（`graph_ml`） | **超图神经网络**：HGNN / HyperGCN / HNHN / UniGNN（`hyper_ml/operators.py`） |

### 3. 精简掉的部分（本地优先）

- **无 BFF、无前端**：Agent 直接经引擎 HTTP 访问，少一跳。
- **无外部图数据库 / 无 Docker 强依赖**：默认文件存储（`HYPER_STORAGE_BACKEND=file`），
  一个 Python 进程跑通引擎；Agent/MCP 只需 `httpx` + `mcp`。
- **记忆精简为会话窗口**：`ConversationMemory`（内存 + 可选单文件落盘），
  去掉了长期记忆/技能/子智能体等重型子系统，保留清晰的扩展点。
- **模型网关精简**：仅保留 OpenAI 兼容的非流式 `complete`，去掉 SSE 兼容层。

### 4. 关键文件索引

| 关注点 | 文件 |
| --- | --- |
| 超图数据容器（只读） | [hypergraph_data.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/hypergraph_data.py) |
| 序列化格式 `hypergraph_data.v1` | [io.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/io.py)、[codec.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/codec.py) |
| 纯函数结构层 | [hypergraph_structure.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/hypergraph_structure.py) |
| 经典算法分发 | [compute.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/compute.py) |
| 工具目录 SSOT | [tool_catalog.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/tool_catalog.py) |
| 服务层（会话/数据集/作业编排） | [service.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/service.py) |
| HTTP 路由 | [app.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/app.py) |
| HGNN 算子 | [hyper_ml/operators.py](file:///home/user/GSK/mgao/HyperAgent/hyper_ml/operators.py) |
| HGNN 前向/反向 + Adam | [hyper_ml/model.py](file:///home/user/GSK/mgao/HyperAgent/hyper_ml/model.py) |
| 训练 / 推理 | [hyper_ml/trainer.py](file:///home/user/GSK/mgao/HyperAgent/hyper_ml/trainer.py)、[hyper_ml/infer.py](file:///home/user/GSK/mgao/HyperAgent/hyper_ml/infer.py) |
| MCP 动态注册 | [mcp_service/bridge.py](file:///home/user/GSK/mgao/HyperAgent/mcp_service/bridge.py) |
| 唯一出站 HTTP 通道 | [mcp_service/client.py](file:///home/user/GSK/mgao/HyperAgent/mcp_service/client.py) |
| Agent 循环 | [agent_runtime/agent.py](file:///home/user/GSK/mgao/HyperAgent/agent_runtime/agent.py) |
| Agent 工具桥 | [agent_runtime/tool_bridge.py](file:///home/user/GSK/mgao/HyperAgent/agent_runtime/tool_bridge.py) |

### 5. 一次请求的完整路径（含异步）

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
