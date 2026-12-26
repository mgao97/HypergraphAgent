# One tool catalog drives HTTP, MCP and the agent

The same 25 tools are reachable over HTTP, MCP and the agent's tool list. Each surface would need a name, a
description and a JSON schema, and three copies drift. `hyper_engine/tool_catalog.py` holds `TOOLS` as the
single definition; `GET /tools`, the MCP registration in `mcp_service/bridge.py` and the agent's tool list all
read it.

`tool_execution.py` adds per-tool metadata (`writes_session`, `requires_hypergraph`), and `validate_catalog()`
checks catalog entries against `compute.TOOL_METHODS`. Adding a tool means implementing it, appending one spec
and declaring its resource use; the three surfaces update without further edits.

The cost is two files per tool: a spec and an implementation that must agree on the name, with validation
catching a mismatch at test time rather than at deployment. The same `description` is consumed by the model
and by human readers, so it has to serve both.
