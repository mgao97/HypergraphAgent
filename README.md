# HypergraphAgent

**面向超图（hypergraph）数据的智能体工程骨架** · *An agent engineering skeleton for hypergraph data*

![version](https://img.shields.io/badge/version-0.1.0-blue)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![status](https://img.shields.io/badge/status-pre--release-orange)
![license](https://img.shields.io/badge/license-MIT-green)
![pypi](https://img.shields.io/badge/pypi-HypergraphAgent-blue)

把超图的数据、经典算法与超图神经网络（HGNN 家族）统一封装成“引擎工具”，再交给大模型编排，形成
**自然语言 → 工具调用 → 超图分析 / 训练 / 推理 → 结论** 的闭环。
结构借鉴 iGraph 的分层工程（引擎 / MCP / Agent + 工具目录单一真相源），但为超图场景**全新重写**，并坚持**轻量本地优先**：核心链路不依赖 Docker / 外部图数据库，一个 Python 进程即可跑通。

> HypergraphAgent wraps hypergraph data, classic algorithms and hypergraph neural networks (HGNN family) as "engine tools", then lets an LLM orchestrate them into a natural-language → tool-call → analysis/training/inference closed loop. It borrows iGraph's layered structure but is rewritten for hypergraphs, and stays **lightweight & local-first**: the core path needs no Docker and no external graph database.

---

## 目录 · Contents

1. 这是什么 · What It Is
2. 核心特性 · Key Features
3. 架构总览 · Architecture
4. 快速开始 · Quick Start
5. 使用方式 · Usage
6. 工具目录 · Tool Catalog
7. 配置项 · Configuration
8. 项目结构 · Project Layout
9. 部署与外网访问 · Deployment
10. 开发与扩展 · Development & Extension
11. 发布状态与已知限制 · Release Status & Known Limitations
12. 文档导航 · Documentation
13. 设计原则 · Design Principles
14. 许可证与贡献 · License & Contributing
附录 A · iGraph → HypergraphAgent 映射 · Appendix A

---

## 1. 这是什么 · What It Is

HypergraphAgent 是一个**本地优先的超图智能体后端**：一个 FastAPI 引擎（`hyper_engine`）提供服务，一个 MCP 转发层（`mcp_service`）把引擎的 25 个工具动态暴露为 MCP 工具，一个 Agent 运行时（`agent_runtime`）负责把大模型与工具编排起来。三者严格单向依赖：`agent_runtime → mcp_service → hyper_engine`。

**它适合：** 想用自然语言驱动超图分析 / 训练 / 推理的研究与工程场景；想给任意 MCP 客户端接入一套超图工具；想在本机或内网快速起一个可解释、可扩展的超图计算服务。

**它不适合（当前边界）：**
- 不是通用图/知识图谱平台——数据模型是**超图**（关联矩阵 COO），不处理属性图查询语言。
- 不是多租户生产级服务——鉴权只有单一 API Key，无用户体系、无配额、无限流。
- 不是分布式训练框架——HGNN 为单机纯 numpy/scipy 实现。

<details>
<summary><b>English</b></summary>

HypergraphAgent is a **local-first hypergraph agent backend**. A FastAPI engine (`hyper_engine`) provides the service; an MCP forwarding layer (`mcp_service`) dynamically exposes the engine's 25 tools as MCP tools; an agent runtime (`agent_runtime`) orchestrates an LLM with those tools. Dependencies are strictly one-way: `agent_runtime → mcp_service → hyper_engine`.

**Good fit:** natural-language-driven hypergraph analysis/training/inference; plugging a hypergraph toolset into any MCP client; a local or intranet hypergraph compute service that is explainable and extensible.

**Not a fit (current scope):** not a general property-graph / knowledge-graph platform; not a multi-tenant production service (single API key, no user system/quota/rate limit); not a distributed training framework (HGNN is single-node pure numpy/scipy).
</details>

---

## 2. 核心特性 · Key Features

| 特性 | 说明 |
| --- | --- |
| **超图原生** | 关联矩阵 COO 数据模型；节点度 / 超边基数 / s-连通分量 / 团·星展开 / 超图原生 PageRank / Jaccard 相似度 |
| **HGNN 家族** | HGNN / HyperGCN / HNHN / UniGNN，纯 numpy/scipy 实现，可直接训练与推理 |
| **工具目录单一真相源（SSOT）** | 25 个工具在一处声明，HTTP / MCP / Agent 三条通道自动对齐 |
| **动态 MCP 注册** | MCP 端按目录用 `inspect.Signature` 生成带真实参数名的 handler，客户端无需硬编码 |
| **异步作业** | 训练等长耗时任务封装为异步作业，状态与进度落 SQLite（WAL） |
| **轻量本地优先** | 默认文件存储、无外部数据库、无 Docker 强依赖，一个 Python 进程跑通全链路 |

<details>
<summary><b>English</b></summary>

- **Hypergraph-native:** incidence-matrix COO model; node degree / hyperedge cardinality / s-connected components / clique & star expansion / native hypergraph PageRank / Jaccard similarity.
- **HGNN family:** HGNN / HyperGCN / HNHN / UniGNN, pure numpy/scipy, trainable and runnable out of the box.
- **Single source of truth (SSOT) tool catalog:** 25 tools declared in one place; HTTP / MCP / Agent stay aligned automatically.
- **Dynamic MCP registration:** handlers with real parameter names generated from the catalog via `inspect.Signature`.
- **Async jobs:** long-running tasks (e.g. training) become jobs with status/progress persisted to SQLite (WAL).
- **Lightweight & local-first:** file storage by default, no external DB, no hard Docker dependency.
</details>

---

## 3. 架构总览 · Architecture

严格单向依赖：`agent_runtime → mcp_service → hyper_engine`。上层不反向依赖，[tool_catalog.py](https://github.com/mgao97/HypergraphAgent/blob/main/hyper_engine/tool_catalog.py) 是唯一的工具真相源。

```
┌──────────────────────────────────────────────────────────────┐
│  agent_runtime/          Agent 运行时（模型编排）             │
│  config · model_gateway · tool_bridge · agent loop · memory   │
└───────────────▲──────────────────────────────┬───────────────┘
                │ 工具声明 / 执行               │ ← 也作为独立 MCP Server
┌───────────────┴──────────────────────────────┴───────────────┐
│  mcp_service/            MCP 层（动态注册 + 纯转发）           │
│  bridge（catalog→MCP工具）· client（唯一出站 HTTP 通道）· stdio│
└───────────────▲──────────────────────────────┬───────────────┘
                │ HTTP（/sessions/{sid}/tools/{name}）           │
┌───────────────┴──────────────────────────────┴───────────────┐
│  hyper_engine/           超图引擎（数据 + 计算 + 服务）        │
│  app(FastAPI) · service · session · job_manager               │
│  tool_catalog(SSOT) · tool_execution · compute · storage      │
│  hyper_ml/               超图神经网络（HGNN/HGCN/HNHN/UniGNN）│
└──────────────────────────────────────────────────────────────┘
```

**一次 Agent 问答的数据流**

```
用户问题
  └─ Agent 循环：system + memory + 问题 → 模型网关(LLM)
        ├─ 模型返回工具调用 → 工具桥 → EngineClient → 引擎 HTTP API
        │        └─ 引擎按 catalog 分发：会话层 / 服务层 / 纯计算(compute)
        │        └─ 结果回灌对话（异步作业自动轮询到终态）
        └─ 模型输出最终答案 → 返回用户
```

更深入的取舍说明（与 iGraph 的对照）见 [ARCHITECTURE.md](https://github.com/mgao97/HypergraphAgent/blob/main/docs/architecture/ARCHITECTURE.md)。

<details>
<summary><b>English</b></summary>

Strictly one-way dependency: `agent_runtime → mcp_service → hyper_engine`. No upward dependency; the tool catalog is the only source of truth. A single Q&A flow: agent loop → LLM gateway → tool call → tool bridge → `EngineClient` → engine HTTP API → dispatch by catalog → result fed back (async jobs are polled to a terminal state automatically) → final answer. See ARCHITECTURE.md for the detailed iGraph comparison.
</details>

---

## 4. 快速开始 · Quick Start

**环境要求：** Python 3.10+（开发环境 3.11），Linux / macOS / WSL。核心链路无需 Docker。

```bash
# 1) 从 PyPI 安装（发行名 HypergraphAgent；导入包名仍为 hyper_engine 等）
pip install HypergraphAgent

# 可选扩展：torch / torch-geometric 后端
pip install "HypergraphAgent[torch]"

# 2) 启动引擎（默认 127.0.0.1:21121，数据根 ./data）
hyperagent api            # 等价于 python -m hyper_engine api

# 3) 自检
curl http://127.0.0.1:21121/health

# 4) 端到端演示（另开一个终端；无需 LLM）
python scripts/demo_hyperagent.py
```

从源码开发安装：`pip install -e ".[dev]"`（含 pytest / build / twine）。数据根可用 `HYPERAGENT_DATA_ROOT` 指定。

<details>
<summary><b>English</b></summary>

**Requirements:** Python 3.10+ (dev env 3.11), Linux/macOS/WSL. No Docker needed for the core path. Install deps, start the engine with `python -m hyper_engine api`, check `curl http://127.0.0.1:21121/health`, then run the end-to-end demo `python scripts/demo_hyperagent.py` (no LLM required) in another terminal.
</details>

---

## 5. 使用方式 · Usage

### 5.1 直接调用 HTTP API

```bash
# 建会话
curl -X POST "http://127.0.0.1:21121/sessions/s1?name=demo"
# 调用任意工具（工具名见第 6 节）
curl -X POST http://127.0.0.1:21121/sessions/s1/tools/compute_node_degrees \
  -H "Content-Type: application/json" -d '{"arguments": {"top_k": 5}}'
```

交互式接口文档：引擎启动后访问 `http://127.0.0.1:21121/docs`（Swagger UI）或 `/openapi.json`。

### 5.2 作为 MCP Server 接入（stdio）

```bash
python -m hyper_engine mcp        # 或 python -m mcp_service
```

任何兼容 MCP 的客户端都可发现全部 25 个工具（动态注册，无需在客户端硬编码）。

### 5.3 运行 Agent（LLM 编排）

```bash
export HYPER_LLM_BASE_URL=http://127.0.0.1:8000/v1
export HYPER_LLM_API_KEY=sk-local
export HYPER_LLM_MODEL=qwen2.5-7b-instruct
export HYPER_ENGINE_URL=http://127.0.0.1:21121

python -m agent_runtime "加载内置数据集 hypergraph-small，说说它的社群结构"
python -m agent_runtime                       # 交互式对话（:reset 清空记忆，:quit 退出）
python -m agent_runtime --mode text "..."     # 无 function calling 的模型
```

### 5.4 可视化调试与案例脚本

| 脚本 | 用途 |
| --- | --- |
| [scripts/engine_repl.py](scripts/engine_repl.py) | 交互式 REPL，手敲工具名+参数边试边看（`:tools` / `:info` / `:reset`），无需 LLM |
| [scripts/case_demo.sh](scripts/case_demo.sh) | 纯 curl 的完整案例：加载数据 → 概览 → 核心节点 → 社群 → PageRank → 训练 → 推理 |
| [scripts/demo_hyperagent.py](scripts/demo_hyperagent.py) | Python 端到端演示（走 EngineClient） |

```bash
python scripts/engine_repl.py
bash scripts/case_demo.sh
```

<details>
<summary><b>English</b></summary>

- **HTTP API:** create a session and POST to `/sessions/{sid}/tools/{name}` with `{"arguments": {...}}`; interactive docs at `/docs`.
- **MCP (stdio):** `python -m hyper_engine mcp` — all 25 tools are discoverable dynamically.
- **Agent (LLM):** set `HYPER_LLM_*` and `HYPER_ENGINE_URL`, then `python -m agent_runtime "..."`. Use `--mode text` for models without function calling.
- **Debug & scripts:** `engine_repl.py` (interactive REPL), `case_demo.sh` (curl walkthrough), `demo_hyperagent.py` (end-to-end Python demo).
</details>

---

## 6. 工具目录 · Tool Catalog

共 **25 个工具 / 9 个分组**，定义于 [tool_catalog.py](https://github.com/mgao97/HypergraphAgent/blob/main/hyper_engine/tool_catalog.py)。

| 分组 | 工具 |
| --- | --- |
| `data` | `load_hypergraph` `clear_hypergraph` `get_hypergraph_info` |
| `structure` | `compute_node_degrees` `compute_hyperedge_cardinalities` `find_s_connected_components` `get_hyperedge_members` `get_node_hyperedges` `find_isolated_nodes` |
| `transform` | `to_clique_graph` `to_star_graph` |
| `centrality` | `compute_centrality` `compute_hypergraph_pagerank` |
| `community` | `detect_communities` |
| `path` | `shortest_path` `average_shortest_path_length` |
| `similarity` | `hyperedge_similarity` `node_similarity` |
| `dataset` | `list_datasets` `load_dataset` `list_builtin_datasets` |
| `ml` | `train_hypergraph_model` `infer_hypergraph_model` `list_models` `delete_model` |

每个工具带完整 description 与 JSON Schema；新增工具只需三步（见第 10 节）。带浏览/搜索的目录见文档网页。

<details>
<summary><b>English</b></summary>

25 tools across 9 groups, defined in `tool_catalog.py` — see the table above. Each tool ships a full description and JSON Schema; adding a tool takes three steps (see §10).
</details>

---

## 7. 配置项 · Configuration

以 [.env.example](.env.example) 为模板（复制为 `.env` 或直接注入环境变量）。

**引擎（hyper_engine）**

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `HYPERAGENT_DATA_ROOT` | `./data` | 所有持久化数据的根目录 |
| `HYPER_ENGINE_HOST` / `HYPER_ENGINE_PORT` | `127.0.0.1` / `21121` | 引擎 HTTP 监听 |
| `HYPER_ENGINE_API_KEY` | 空 | 访问令牌；设置后所有接口需携带 `X-API-Key` 或 `Authorization: Bearer`（`/health` 豁免）。**对外暴露时必填** |
| `HYPER_MCP_PORT` | `21122` | MCP 端口预留 |
| `HYPER_STORAGE_BACKEND` | `file` | 存储后端：`memory` / `file` |

**Agent 运行时（agent_runtime）**

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `HYPER_ENGINE_URL` | `http://{host}:{port}` | 上层访问引擎的地址 |
| `AGENT_RUNTIME_HOST` / `AGENT_RUNTIME_PORT` | `127.0.0.1` / `21120` | Agent 运行时监听（预留） |
| `HYPER_LLM_BASE_URL` / `HYPER_LLM_API_KEY` / `HYPER_LLM_MODEL` | — / — / `qwen2.5-7b-instruct` | OpenAI 兼容模型网关 |
| `HYPER_AGENT_TOOL_MODE` | `native` | `native`（function calling）或 `text`（文本协议） |
| `HYPER_AGENT_MAX_STEPS` | `8` | 单次问答的最大循环步数 |
| `HYPER_AGENT_TEMPERATURE` | `0.2` | 模型温度 |
| `HYPER_AGENT_REQUEST_TIMEOUT` | `180.0` | 单次模型请求超时（秒） |
| `HYPER_AGENT_USER_ID` / `HYPER_AGENT_SESSION_ID` | `agent` / `agent-default` | 同一次运行内所有工具调用共享的身份与会话 |
| `HYPER_AGENT_MEMORY_ROOT` | `{data}/agent_runtime/memory` | 会话记忆落盘根目录 |

<details>
<summary><b>English</b></summary>

Use `.env.example` as a template. **Engine:** `HYPERAGENT_DATA_ROOT`, `HYPER_ENGINE_HOST/PORT`, `HYPER_ENGINE_API_KEY` (required when exposed publicly), `HYPER_MCP_PORT`, `HYPER_STORAGE_BACKEND`. **Agent runtime:** `HYPER_ENGINE_URL`, `AGENT_RUNTIME_HOST/PORT`, `HYPER_LLM_BASE_URL/API_KEY/MODEL`, `HYPER_AGENT_TOOL_MODE`, `HYPER_AGENT_MAX_STEPS`, `HYPER_AGENT_TEMPERATURE`, `HYPER_AGENT_REQUEST_TIMEOUT`, `HYPER_AGENT_USER_ID/SESSION_ID`, `HYPER_AGENT_MEMORY_ROOT`.
</details>

---

## 8. 项目结构 · Project Layout

```
HypergraphAgent/
├─ hyper_engine/        超图引擎：数据 / 序列化 / 存储 / 经典算法 / 会话 / 作业 / HTTP 服务
│  ├─ tool_catalog.py        工具规格 SSOT（25 个）
│  ├─ app.py                 FastAPI 路由     ├─ service.py   服务编排
│  ├─ compute.py             经典算法分发      ├─ job_manager.py / job_progress.py  异步作业
│  ├─ hypergraph_data.py / hypergraph_structure.py / io.py / codec.py   数据与序列化
│  ├─ storage/               存储后端（memory / file）
│  └─ server.py / __main__.py   HTTP 入口（python -m hyper_engine api）
├─ hyper_ml/            超图神经网络：operators / model / trainer / infer / metrics / datasets / artifact_store
├─ mcp_service/         MCP 层：bridge（动态注册）· client（唯一出站 HTTP）· server · __main__
├─ agent_runtime/       Agent 运行时：config · model_gateway · tool_bridge · agent · memory · protocol · runner
├─ scripts/             demo_hyperagent.py · engine_repl.py · case_demo.sh · serve_public.sh
├─ deploy/              Dockerfile · docker-compose.yml · hyperagent-engine.service · .env.example
├─ docs/                architecture/ARCHITECTURE.md · site/index.html（文档网页）
├─ requirements.txt · .env.example · README.md
```

<details>
<summary><b>English</b></summary>

`hyper_engine/` (engine: data/serialization/storage/algorithms/sessions/jobs/HTTP), `hyper_ml/` (HGNN), `mcp_service/` (MCP), `agent_runtime/` (agent), `scripts/`, `deploy/`, `docs/`. See the tree above.
</details>

---

## 9. 部署与外网访问 · Deployment

目标：在本机部署引擎，让其它机器（含跨网络）都能访问；本节给出摘要，更完整的部署说明见 [docs/site/index.html](https://github.com/mgao97/HypergraphAgent/blob/main/docs/site/index.html) 的“部署与外网访问”一节。

**要点速览**

```bash
# 对外监听 + 必开鉴权（绑定 0.0.0.0:21121）
export HYPER_ENGINE_API_KEY=$(openssl rand -hex 16)
bash scripts/serve_public.sh
```

- 引擎自身**不提供 TLS**，跨公网务必走 HTTPS 反代（Caddy / Nginx）。
- 无公网 IP 时用隧道：`cloudflared tunnel --url http://127.0.0.1:21121` 或 `ngrok http 21121`。
- 客户端对接：设置 `HYPER_ENGINE_URL` 与 `HYPER_ENGINE_API_KEY` 即可（MCP / Agent 会自动带令牌）。

**本仓部署产物（二选一）**

| 产物 | 路径 | 说明 |
| --- | --- | --- |
| 镜像定义 | [deploy/Dockerfile](deploy/Dockerfile) | 多阶段、非 root、只读根、数据卷 `/data` |
| 编排 | [deploy/docker-compose.yml](deploy/docker-compose.yml) | 端口/卷/加固/重启策略一站式 |
| systemd 单元 | [deploy/hyperagent-engine.service](deploy/hyperagent-engine.service) | 原生 Python 托管，开机自启 + 崩溃重启 |

```bash
# Docker Compose（推荐）
cp deploy/.env.example deploy/.env
sed -i "s/change-me.*/$(openssl rand -hex 32)/" deploy/.env
docker compose -f deploy/docker-compose.yml up -d --build
```

> 令牌等同密码：勿提交到 git、勿写进镜像；数据目录需持久化（`HYPERAGENT_DATA_ROOT`）。

<details>
<summary><b>English</b></summary>

Deploy locally and expose to other machines. Listen on `0.0.0.0` and always set `HYPER_ENGINE_API_KEY`; the engine has no TLS, so use an HTTPS reverse proxy (Caddy/Nginx) or a tunnel (cloudflared/ngrok) for public access. Docker Compose and a systemd unit are provided under `deploy/`. Persist the data directory.
</details>

---

## 10. 开发与扩展 · Development & Extension

**新增一个超图算法 / 工具（4 步）：**

1. 在 [compute.py](https://github.com/mgao97/HypergraphAgent/blob/main/hyper_engine/compute.py) 实现算法并登记进 `TOOL_METHODS`；
2. 在 [tool_catalog.py](https://github.com/mgao97/HypergraphAgent/blob/main/hyper_engine/tool_catalog.py) 追加一条规格（name / description / inputSchema / category）；
3. 在 [tool_execution.py](https://github.com/mgao97/HypergraphAgent/blob/main/hyper_engine/tool_execution.py) 声明读写资源；
4. 完成——MCP 注册、Agent 工具声明、HTTP 分发**全部自动生效**。

**新增一个 HGNN 算子：** 在 [operators.py](hyper_ml/operators.py) 增加算子分支，并在 `MODELS` 中登记名称，即可被 `train_hypergraph_model` 直接使用。

> 工程现状（测试 / CI / 打包）见第 11 节。

<details>
<summary><b>English</b></summary>

Adding a tool: implement in `compute.py` (register in `TOOL_METHODS`) → append a spec in `tool_catalog.py` → declare resources in `tool_execution.py`. MCP registration, agent tool declaration and HTTP dispatch all take effect automatically. Adding an HGNN operator: add a branch in `operators.py` and register its name in `MODELS`. See §11 for engineering status (tests/CI/packaging).
</details>

---

## 11. 发布状态与已知限制 · Release Status & Known Limitations

**结论：**“**可运行 / 可部署 / 可分发**”均已就绪，发布阻塞项已清零，剩余为已知设计取舍。

**已具备**

- 分层清晰、工具目录单一真相源；约 6.2k 行 Python / 61 个受控文件
- 可安装包：`pyproject.toml`（PEP 621）+ console_scripts（`hyperagent` / `hyperagent-agent`），发行名 `HypergraphAgent`
- 许可证：MIT（`LICENSE`）
- 测试与 CI：最小回归测试套件 + GitHub Actions（3.10/3.11/3.12 测试、构建、元数据校验、Trusted Publishing）
- 部署产物齐全：Dockerfile（多阶段 / 非 root / 只读根）、docker-compose、systemd 单元、`serve_public.sh`
- 安全基线：API Key 鉴权（`hmac.compare_digest` 常量时间比较）、`.env` 已 gitignore、密钥运行期注入
- 文档：本 README + [架构说明](https://github.com/mgao97/HypergraphAgent/blob/main/docs/architecture/ARCHITECTURE.md) + [文档网页](https://github.com/mgao97/HypergraphAgent/blob/main/docs/site/index.html)
- 版本单源：`hyper_engine.__version__` 为唯一来源，FastAPI / MCP Server / wheel 均读取它

**已知限制 / 待优化（非阻塞）**

| 项 | 状态 | 说明 |
| --- | --- | --- |
| 依赖版本 | ⚠️ 未锁上限 | 仅 `>=` 下限，避免过严约束；如需完全可复现可加 lock 文件 |
| 多租户安全 | ⚠️ 简化 | 单一 API Key，无用户体系 / 配额 / 限流 |
| 存储后端 | ⚠️ 简化 | 默认文件存储，非并发强一致 |
| PyPI 链接 | ✅ 已填 | `pyproject.toml` 的 `[project.urls]` 与 README 文档链接均指向 `github.com/mgao97/HypergraphAgent` |

**发布检查清单：** ①许可证已定稿（MIT）；②`[project.urls]` 已填；③在 PyPI 配置 Trusted Publisher（Environment=`pypi`）；④`git tag v0.1.0` 并推送触发发布；⑤补 CHANGELOG（可选但建议）。

<details>
<summary><b>English</b></summary>

**Verdict:** runnable, deployable and distributable as a formal package. All release blockers are resolved. **Ready:** PEP 621 packaging (`HypergraphAgent`) with console scripts, MIT license, regression tests, multi-version CI with build/metadata checks and Trusted Publishing, layered design + SSOT catalog, full deploy artifacts, API-key auth, single-sourced version. **Remaining trade-offs:** unpinned upper dependency bounds, simplified single-key auth, file storage only, repository URLs to fill in `pyproject.toml`.
</details>

---

## 12. 文档导航 · Documentation

| 文档 | 内容 |
| --- | --- |
| [README.md](https://github.com/mgao97/HypergraphAgent/blob/main/README.md) | 本文件——入口：快速开始、使用方式、配置、部署摘要 |
| [docs/architecture/ARCHITECTURE.md](https://github.com/mgao97/HypergraphAgent/blob/main/docs/architecture/ARCHITECTURE.md) | 开发者视角：iGraph 框架梳理 + HypergraphAgent 落地取舍 |
| [docs/site/index.html](https://github.com/mgao97/HypergraphAgent/blob/main/docs/site/index.html) | 文档网页：可搜索的工具目录、HTTP API、部署指南（单文件静态站） |
| `http://127.0.0.1:21121/docs` | 引擎启动后的交互式 API 文档（Swagger UI） |

<details>
<summary><b>English</b></summary>

README (entry point), ARCHITECTURE.md (developer view), docs/site/index.html (browsable static docs), and `/docs` (live Swagger UI).
</details>

---

## 13. 设计原则 · Design Principles

- **工具目录单一真相源**：新增能力只在一处声明，三条通道（HTTP / MCP / Agent）自动对齐。
- **分层单向依赖**：引擎不感知 Agent，MCP / Agent 不反向依赖引擎内部实现。
- **纯转发，无重复业务逻辑**：上层只是“目录 + 转发 + 结果整形”，行为与直连 HTTP 完全一致。
- **轻量本地优先**：默认文件存储、无外部数据库、无 Docker 依赖即可跑通全链路。

<details>
<summary><b>English</b></summary>

Single source of truth for tools; strictly one-way layering; pure forwarding with no duplicated business logic; lightweight and local-first.
</details>

---

## 14. 许可证与贡献 · License & Contributing

- **许可证：** MIT，详见 `LICENSE`。版权归属如有不同请在该文件中调整。
- **贡献：** 欢迎提交 Issue / PR。新增能力请遵循第 10 节的 4 步流程，并保持工具目录为唯一声明处。

<details>
<summary><b>English</b></summary>

License: MIT (see `LICENSE`). Contributions welcome via issues/PRs; follow the 4-step flow in §10 and keep the tool catalog as the single declaration point.
</details>

---

## 附录 A · iGraph → HypergraphAgent 映射 · Appendix A

| iGraph 概念 | HypergraphAgent 对应 | 说明 |
| --- | --- | --- |
| Graph Engine（属性图） | `hyper_engine`（超图） | 数据模型由属性图换成关联矩阵超图 |
| graph_ml | `hyper_ml`（超图神经网络） | 由 GNN 换成 HGNN 家族（HGNN/HGCN/HNHN/UniGNN） |
| graph tool catalog | [tool_catalog.py](https://github.com/mgao97/HypergraphAgent/blob/main/hyper_engine/tool_catalog.py) | 同样是“工具规格唯一真相源” |
| mcp_service（动态注册 + 转发） | `mcp_service` | 结构一致：catalog → MCP 工具 → 转发 |
| agent_runtime / AgentOS | `agent_runtime` | 精简为：网关 + 工具桥 + 循环 + 记忆 |
| backend(BFF) / frontend | **跳过** | 本地优先，Agent 直接经引擎 HTTP 访问 |
| Graph Data JSON 格式 | `hypergraph_data.v1`（[io.py](https://github.com/mgao97/HypergraphAgent/blob/main/hyper_engine/io.py) / [codec.py](https://github.com/mgao97/HypergraphAgent/blob/main/hyper_engine/codec.py)） | 关联矩阵 COO 序列化 |
