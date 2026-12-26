# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-14

Initial release.

### Added

- Hypergraph engine (`hyper_engine`): incidence-matrix COO data model; `hypergraph_data.v1` JSON and NPZ serialization; file and memory storage backends; 16 classical algorithms; session and async job management; FastAPI HTTP service.
- Hypergraph neural networks (`hyper_ml`): HGNN, HyperGCN, HNHN and UniGNN in numpy/scipy; training, inference, metrics, model artifacts and three built-in datasets.
- MCP layer (`mcp_service`): dynamic tool registration and one outbound HTTP client.
- Agent runtime (`agent_runtime`): OpenAI-compatible model gateway, tool bridge, agent loop, conversation memory, native and text tool protocols.
- Single-source tool catalog with 25 tools in 9 groups.
- Packaging via `pyproject.toml` and console scripts `hyperagent` and `hyperagent-agent`.
- Dockerfile, Docker Compose, systemd unit and `scripts/serve_public.sh`.
- Tests, CI for Python 3.10-3.12 and a PyPI Trusted Publishing workflow.
