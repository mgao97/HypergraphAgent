# HyperAgent

面向**超图（hypergraph）数据**的智能体工程骨架：把超图的数据、经典算法与
超图神经网络（HGNN 家族）统一封装成"引擎工具"，再交给大模型编排，
形成"自然语言 → 工具调用 → 超图分析/训练/推理 → 结论"的闭环。

项目借鉴 iGraph 的模块化工程结构（引擎 / MCP / Agent 分层 + 工具目录单一真相源），
但为超图场景**全新重写**，并坚持**轻量本地优先**：核心链路不依赖 Docker /
外部图数据库，一个 Python 进程即可跑通。

---

## 1. 架构总览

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

**严格单向依赖**：`agent_runtime → mcp_service → hyper_engine`。
上层不反向依赖，工具目录（`hyper_engine/tool_catalog.py`）是唯一的工具真相源。

### 数据流（一次 Agent 问答）

```
用户问题
  └─ Agent 循环：system + memory + 问题 → 模型网关(LLM)
        ├─ 模型返回工具调用 → 工具桥 → EngineClient → 引擎 HTTP API
        │        └─ 引擎按 catalog 分发：会话层 / 服务层 / 纯计算(compute)
        │        └─ 结果回灌对话（异步作业自动轮询到终态）
        └─ 模型输出最终答案 → 返回用户
```

---

## 2. 模块清单

| 模块 | 职责 | 关键文件 |
| --- | --- | --- |
| `hyper_engine/` | 超图数据容器、序列化、存储后端、经典算法、会话与异步作业、HTTP 服务 | [tool_catalog.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/tool_catalog.py)、[service.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/service.py)、[compute.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/compute.py) |
| `hyper_ml/` | 超图神经网络：算子、训练、推理、指标、模型工件、内置数据集 | [model.py](file:///home/user/GSK/mgao/HyperAgent/hyper_ml/model.py)、[trainer.py](file:///home/user/GSK/mgao/HyperAgent/hyper_ml/trainer.py) |
| `mcp_service/` | 把工具目录动态注册为 MCP 工具并转发到引擎 | [bridge.py](file:///home/user/GSK/mgao/HyperAgent/mcp_service/bridge.py)、[client.py](file:///home/user/GSK/mgao/HyperAgent/mcp_service/client.py) |
| `agent_runtime/` | 配置、模型网关、工具桥、Agent 循环、会话记忆 | [agent.py](file:///home/user/GSK/mgao/HyperAgent/agent_runtime/agent.py)、[tool_bridge.py](file:///home/user/GSK/mgao/HyperAgent/agent_runtime/tool_bridge.py) |

### 工具目录（SSOT，共 25 个工具）

| 分组 | 工具 |
| --- | --- |
| data | `load_hypergraph` `clear_hypergraph` `get_hypergraph_info` |
| structure | `compute_node_degrees` `compute_hyperedge_cardinalities` `find_s_connected_components` `get_hyperedge_members` `get_node_hyperedges` `find_isolated_nodes` |
| transform | `to_clique_graph` `to_star_graph` |
| centrality | `compute_centrality` `compute_hypergraph_pagerank` |
| community | `detect_communities` |
| path | `shortest_path` `average_shortest_path_length` |
| similarity | `hyperedge_similarity` `node_similarity` |
| dataset | `list_datasets` `load_dataset` `list_builtin_datasets` |
| ml | `train_hypergraph_model` `infer_hypergraph_model` `list_models` `delete_model` |

---

## 3. 快速开始

### 3.1 安装

```bash
pip install -r requirements.txt      # 核心（numpy/scipy/networkx/fastapi/mcp/httpx…）
# 可选：Agent 需要 openai SDK；HGNN 如需 GPU/torch 后端可另装 torch
pip install openai
```

### 3.2 启动引擎（HTTP）

```bash
python -m hyper_engine api           # 默认 127.0.0.1:21121，数据根 ./data
# 或指定：
HYPERAGENT_DATA_ROOT=./data HYPER_ENGINE_PORT=21121 python -m hyper_engine api
```

自检：

```bash
curl http://127.0.0.1:21121/health
```

### 3.3 以 MCP Server 方式接入（stdio）

```bash
python -m hyper_engine mcp
```

任何兼容 MCP 的客户端都可发现引擎的全部 25 个工具（动态注册，无需在客户端硬编码）。

### 3.4 运行 Agent

```bash
# 配置一个 OpenAI 兼容的模型网关
export HYPER_LLM_BASE_URL=http://127.0.0.1:8000/v1
export HYPER_LLM_API_KEY=sk-local
export HYPER_LLM_MODEL=qwen2.5-7b-instruct
export HYPER_ENGINE_URL=http://127.0.0.1:21121

python -m agent_runtime "加载内置数据集 hypergraph-small，说说它的社群结构"
python -m agent_runtime                       # 交互式对话
python -m hyper_engine agent "..."            # 等价写法
```

### 3.5 端到端 Demo（无需 LLM）

```bash
python scripts/demo_hyperagent.py            # 需先启动引擎
```

---

## 4. 环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `HYPERAGENT_DATA_ROOT` | `./data` | 所有持久化数据的根目录 |
| `HYPER_ENGINE_HOST` / `HYPER_ENGINE_PORT` | `127.0.0.1` / `21121` | 引擎 HTTP 监听 |
| `HYPER_ENGINE_API_KEY` | 空 | 访问令牌；设置后所有接口需携带 `X-API-Key: <token>` 或 `Authorization: Bearer <token>`（`/health` 豁免）。**对外暴露时必填** |
| `HYPER_ENGINE_URL` | `http://{host}:{port}` | 上层访问引擎的地址 |
| `HYPER_MCP_PORT` | `21122` | MCP 端口预留 |
| `HYPER_LLM_BASE_URL` / `HYPER_LLM_API_KEY` / `HYPER_LLM_MODEL` | — | OpenAI 兼容模型网关 |
| `HYPER_AGENT_USER_ID` / `HYPER_AGENT_SESSION_ID` | `agent` / `agent-default` | Agent 使用的身份与会话 |
| `HYPER_AGENT_TOOL_MODE` | `native` | `native`（function calling）或 `text`（文本协议） |
| `HYPER_AGENT_MAX_STEPS` | `8` | 单次问答的最大循环步数 |
| `HYPER_STORAGE_BACKEND` | `file` | 存储后端：`memory` / `file` |

---

## 5. iGraph → HyperAgent 映射

| iGraph 概念 | HyperAgent 对应 | 说明 |
| --- | --- | --- |
| Graph Engine（属性图） | `hyper_engine`（超图） | 数据模型由属性图换成**关联矩阵超图** |
| graph_ml | `hyper_ml`（超图神经网络） | 由 GNN 换成 HGNN 家族（HGNN/HGCN/HNHN/UniGNN） |
| graph tool catalog | `tool_catalog.py` | 同样是"工具规格唯一真相源" |
| mcp_service（动态注册 + 转发） | `mcp_service` | 结构一致：catalog → MCP 工具 → 转发 |
| agent_runtime / AgentOS | `agent_runtime` | 精简为：网关 + 工具桥 + 循环 + 记忆 |
| backend(BFF) / frontend | **跳过** | 本地优先，Agent 直接经引擎 HTTP 访问 |
| Graph Data JSON 格式 | `hypergraph_data.v1`（`io.py`/`codec.py`） | 关联矩阵 COO 序列化 |

---

## 6. 扩展指南

**新增一个超图算法/工具**（详见 [tool_catalog.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/tool_catalog.py) 顶部注释）：

1. 在 [compute.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/compute.py) 实现算法并登记进 `TOOL_METHODS`；
2. 在 `tool_catalog.py` 追加一条规格（name / description / inputSchema / category）；
3. 在 [tool_execution.py](file:///home/user/GSK/mgao/HyperAgent/hyper_engine/tool_execution.py) 声明读写资源；
4. 完成——MCP 注册、Agent 工具声明、HTTP 分发**全部自动生效**。

**新增一个 HGNN 算子**：在 [operators.py](file:///home/user/GSK/mgao/HyperAgent/hyper_ml/operators.py) 增加算子分支，
并在 `MODELS` 中登记名称即可被 `train_hypergraph_model` 直接使用。

---

## 7. 设计原则

- **工具目录单一真相源**：任何新增能力只在一处声明，三条通道（HTTP/MCP/Agent）自动对齐。
- **分层单向依赖**：引擎不感知 Agent，MCP/Agent 不反向依赖引擎内部实现。
- **纯转发，无重复业务逻辑**：上层只是"目录 + 转发 + 结果整形"，行为与直连 HTTP 完全一致。
- **轻量本地优先**：默认文件存储、无外部数据库、无 Docker 依赖即可跑通全链路。

---

## 8. 部署与外网访问

目标：在本机部署引擎，让**其它机器（含跨网络）**都能访问。

### 8.1 对外监听 + 开启鉴权

```bash
cd HyperAgent
export HYPER_ENGINE_API_KEY=$(openssl rand -hex 16)   # 生成并妥善保存
bash scripts/serve_public.sh                           # 绑定 0.0.0.0:21121
```

等价裸命令：

```bash
HYPER_ENGINE_HOST=0.0.0.0 HYPER_ENGINE_API_KEY=<token> python -m hyper_engine api
```

> 引擎自身不提供 TLS。**跨公网务必走 HTTPS 反代**，否则令牌会明文传输。

### 8.2 暴露方式（按是否具备公网 IP 二选一）

**A. 有公网 IP / 云服务器**

安全组/防火墙放通端口（推荐只开 443），并用 Nginx/Caddy 做 HTTPS 反代。

Caddy（自动申请证书）示例：

```caddyfile
hyper.example.com {
    reverse_proxy 127.0.0.1:21121
}
```

Nginx 示例：

```nginx
server {
    listen 443 ssl;
    server_name hyper.example.com;
    ssl_certificate     /etc/ssl/hyper.crt;
    ssl_certificate_key /etc/ssl/hyper.key;
    location / {
        proxy_pass http://127.0.0.1:21121;
        proxy_set_header Host $host;
        proxy_read_timeout 600s;   # 训练等长请求
    }
}
```

**B. 没有公网 IP（位于 NAT / 家庭网络后）——用隧道**

- **cloudflared**（免费、无需开放端口）：
  ```bash
  cloudflared tunnel --url http://127.0.0.1:21121
  ```
  会得到一个 `https://xxx.trycloudflare.com` 公网地址。
- 或 **ngrok**：`ngrok http 21121`。
- 或自建 **frp**：frps 跑在有公网的服务器上，frpc 在本机。

### 8.3 客户端如何连接

其它机器（或 Agent / demo）只需：

```bash
export HYPER_ENGINE_URL=https://hyper.example.com     # 或隧道地址
export HYPER_ENGINE_API_KEY=<与服务器相同的 token>
python scripts/demo_hyperagent.py
```

curl 验证：

```bash
curl -H "X-API-Key: <token>" https://hyper.example.com/health
# 未带令牌访问业务接口会返回 401
```

> MCP（stdio）与 Agent 都经 `EngineClient` 出站，会自动带上 `HYPER_ENGINE_API_KEY`，无需额外配置。

### 8.4 生产注意

- 令牌等同密码：勿提交到 git、勿写进镜像，用环境变量/密钥管理注入。
- 在反代层再加限流与 IP 白名单；长请求要调大 `proxy_read_timeout`。
- 数据目录需持久化（`HYPERAGENT_DATA_ROOT`）；容器化时挂载为卷。

### 8.5 本仓部署产物（二选一）

| 产物 | 路径 | 说明 |
| --- | --- | --- |
| 镜像定义 | [deploy/Dockerfile](file:///home/user/GSK/mgao/HyperAgent/deploy/Dockerfile) | 多阶段构建、非 root、只读根、数据卷 `/data` |
| 编排 | [deploy/docker-compose.yml](file:///home/user/GSK/mgao/HyperAgent/deploy/docker-compose.yml) | 端口/卷/加固/重启策略一站式 |
| systemd 单元 | [deploy/hyperagent-engine.service](file:///home/user/GSK/mgao/HyperAgent/deploy/hyperagent-engine.service) | 原生 Python 托管，开机自启 + 崩溃重启 + 内核级加固 |
| 部署变量 | [deploy/.env.example](file:///home/user/GSK/mgao/HyperAgent/deploy/.env.example) | 令牌与监听绑定 |

**方式 A：Docker Compose（推荐，端口默认只绑本机，由反代对外）**

```bash
cd HyperAgent
cp deploy/.env.example deploy/.env
sed -i "s/change-me.*/$(openssl rand -hex 32)/" deploy/.env     # 写入强令牌
docker compose -f deploy/docker-compose.yml up -d --build
docker compose -f deploy/docker-compose.yml logs -f
```

自检（默认只在本机可达）：

```bash
TOKEN=$(grep HYPER_ENGINE_API_KEY deploy/.env | cut -d= -f2)
curl -H "X-API-Key: $TOKEN" http://127.0.0.1:21121/health
```

> 容器端口默认绑定 `127.0.0.1`。要直接对外（无 TLS、不推荐）把 `deploy/.env`
> 里的 `HYPER_ENGINE_BIND` 改成 `0.0.0.0`；跨公网仍应走 8.2 的 HTTPS 反代。

**方式 B：systemd 原生托管（更轻量、加固最彻底，无需 Docker）**

安装步骤见 [hyperagent-engine.service](file:///home/user/GSK/mgao/HyperAgent/deploy/hyperagent-engine.service) 头部注释
（建用户 → 部署到 `/opt/HyperAgent` → 写 `/etc/hyperagent/engine.env` → `enable --now`）。
数据目录由 systemd 自动创建为 `/var/lib/hyperagent`（`StateDirectory`）。

两种方式都默认**只监听本机**，对外统一经 8.2 的 Nginx/Caddy 以 HTTPS 暴露，
从而"其它机器（含跨网络）"用 `https://<域名>` + 令牌访问（客户端接法见 8.3）。
