"""Default .env template written by ``hyperagent init``."""

from __future__ import annotations

DEFAULT_ENV_TEMPLATE = """# HypergraphAgent environment configuration
# Edit this file, then run `hyperagent api`, `hyperagent demo`, or `python -m agent_runtime`.
# Never commit .env to Git.

# --- Engine ---
HYPER_ENGINE_HOST=127.0.0.1
HYPER_ENGINE_PORT=21121
HYPER_ENGINE_URL=http://127.0.0.1:21121
HYPERAGENT_DATA_ROOT=./data
# Leave empty for local-only use. Set a strong token before exposing the engine.
HYPER_ENGINE_API_KEY=

# --- Model gateway (OpenAI-compatible) ---
# Required by the Agent. The no-LLM demo works without these values.
HYPER_LLM_BASE_URL=
HYPER_LLM_API_KEY=
HYPER_LLM_MODEL=qwen2.5-7b-instruct
# native = OpenAI function calling (recommended); text = text protocol
HYPER_AGENT_TOOL_MODE=native
"""
