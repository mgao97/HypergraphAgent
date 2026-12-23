# Local-first: no BFF and no frontend

The engine exposes a FastAPI service on `127.0.0.1:21121`; the MCP layer and the agent call it over HTTP.
There is no backend-for-frontend and no web frontend in the repository.

Keeping the stack at three packages (`agent_runtime`, `mcp_service`, `hyper_engine`) keeps the install light:
the engine runs as a single Python process with a file or memory storage backend and no external database.
Sessions, hypergraphs, datasets and model artifacts stay under `HYPERAGENT_DATA_ROOT`.

The trade-off is user-facing: there are no accounts, projects, quotas or per-user workspaces, and no browser
UI. Those belong to a future front end that reuses the existing HTTP API rather than to the engine.
