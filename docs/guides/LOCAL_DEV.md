# Local development

Run the engine, the MCP server, and the agent runtime on one machine. No Docker and no external database are required.

## Requirements

- Python 3.10 or newer (the development environment uses 3.11).
- Linux, macOS, or WSL.

## Install

From a checkout, with test and build tools:

```bash
pip install -e ".[dev]"
```

From PyPI:

```bash
pip install HypergraphAgent
```

`torch` and `torch-geometric` are optional (`HypergraphAgent[torch]`). The HGNN operators are implemented with numpy and scipy and do not need them.

## Start the engine

```bash
hyperagent api            # equivalent to: python -m hyper_engine api
```

The engine listens on `127.0.0.1:21121` and keeps its data under `./data`.

```bash
curl http://127.0.0.1:21121/health
# {"status":"ok","service":"hyper_engine","sessions":0}
```

## Demo without an LLM

```bash
python scripts/demo_hyperagent.py
```

Loads `hypergraph-small`, prints its structure, degrees, communities and PageRank, trains an HGNN, runs inference and lists saved models. It calls the same HTTP API that MCP and the agent use.

## MCP server (stdio)

```bash
python -m hyper_engine mcp      # or: python -m mcp_service
```

## Agent

```bash
export HYPER_LLM_BASE_URL=http://127.0.0.1:8000/v1
export HYPER_LLM_API_KEY=sk-local
export HYPER_LLM_MODEL=qwen2.5-7b-instruct
export HYPER_ENGINE_URL=http://127.0.0.1:21121

python -m agent_runtime "Load the built-in dataset hypergraph-small and describe its communities"
python -m agent_runtime                 # interactive; :reset clears memory, :quit exits
python -m agent_runtime --mode text "…" # models without function calling
```

## Interactive tools

| Script | What it does |
| --- | --- |
| `scripts/engine_repl.py` | Calls tools by name with JSON arguments; `:tools`, `:info`, `:reset`, `:help`, `:quit` |
| `scripts/case_demo.sh` | Complete curl walkthrough: load data, overview, central nodes, communities, PageRank, training, inference |
| `scripts/demo_hyperagent.py` | Python end-to-end demo through `EngineClient` |

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `HYPERAGENT_DATA_ROOT` | `./data` | Root of all persisted data |
| `HYPER_ENGINE_HOST` / `HYPER_ENGINE_PORT` | `127.0.0.1` / `21121` | Engine HTTP listener |
| `HYPER_ENGINE_API_KEY` | empty | Enables API key auth when set |
| `HYPER_ENGINE_URL` | `http://{host}:{port}` | Engine address used by MCP and the agent |
| `HYPER_STORAGE_BACKEND` | `file` | `file` or `memory` |
| `HYPER_LLM_BASE_URL` / `HYPER_LLM_API_KEY` / `HYPER_LLM_MODEL` | — | OpenAI-compatible model gateway |
| `HYPER_AGENT_TOOL_MODE` | `native` | `native` (function calling) or `text` |
| `HYPER_AGENT_MAX_STEPS` | `8` | Maximum loop steps per question |
| `HYPER_AGENT_USER_ID` / `HYPER_AGENT_SESSION_ID` | `agent` / `agent-default` | Identity and session shared by one run |
| `HYPER_AGENT_TEMPERATURE` | `0.2` | Model temperature |
| `HYPER_AGENT_REQUEST_TIMEOUT` | `180` | Model request timeout in seconds |
| `HYPER_AGENT_MEMORY_ROOT` | `{data}/agent_runtime/memory` | Conversation memory on disk |
| `HYPER_MCP_USER_ID` / `HYPER_MCP_SESSION_ID` | `mcp` / … | Identity used by MCP outbound calls |
| `HYPER_MCP_JOB_TIMEOUT` | `600` | Seconds to wait for async jobs over MCP |

See also [`.env.example`](../../.env.example) for a local configuration template.

## Troubleshooting

- **401** — the engine has `HYPER_ENGINE_API_KEY` set, the client does not. `EngineClient` reads the same variable.
- **Connection refused** — the engine URL and port must match `HYPER_ENGINE_URL`.
- **"requires a hypergraph"** — the session has no graph yet; call `load_hypergraph` or `load_dataset` first.
