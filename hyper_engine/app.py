"""Hyper Engine FastAPI app factory.

Routes only handle parameter parsing and authentication (a lightweight user header here); all business
logic is delegated to HyperEngineService, keeping HTTP and MCP behavior consistent.
"""

from __future__ import annotations

import hmac
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from hyper_engine import __version__
from hyper_engine.env import engine_api_key
from hyper_engine.service import HyperEngineService

_DEFAULT_USER = "default"
_USER_HEADERS = ("X-User-ID", "X-User-Id", "X-User")
_AUTH_EXEMPT_PATHS = {"/", "/health", "/docs", "/openapi.json", "/docs/oauth2-redirect"}
_API_KEY_HEADERS = ("X-API-Key", "X-Api-Key")


def _get_user_id(request: Request) -> str:
    for header in _USER_HEADERS:
        value = request.headers.get(header)
        if value:
            return value.strip()
    return _DEFAULT_USER


def _extract_api_key(request: Request) -> str:
    for header in _API_KEY_HEADERS:
        value = request.headers.get(header)
        if value:
            return value.strip()
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def _install_api_key_auth(app: FastAPI, api_key: str) -> None:
    """Once a token is set (HYPER_ENGINE_API_KEY), all requests except exempt paths must carry a matching token.

    Leave it empty to disable validation entirely, matching local development behavior.
    """
    if not api_key:
        return

    @app.middleware("http")
    async def _auth_guard(request: Request, call_next):  # noqa: ANN001
        if request.method == "OPTIONS" or request.url.path in _AUTH_EXEMPT_PATHS:
            return await call_next(request)
        if not hmac.compare_digest(_extract_api_key(request), api_key):
            return JSONResponse(
                {"success": False, "error": "未授权：缺少或错误的 API Key"},
                status_code=401,
            )
        return await call_next(request)


class LoadHypergraphTextReq(BaseModel):
    hyperedge_text: str
    name: str = ""


class ToolInvokeReq(BaseModel):
    arguments: Dict[str, Any] = Field(default_factory=dict)


def create_app(service: Optional[HyperEngineService] = None) -> FastAPI:
    svc = service or HyperEngineService()
    app = FastAPI(title="HypergraphAgent Engine", version=__version__)
    # Install auth first (inner layer), then CORS (outer layer), so 401 responses also carry CORS headers.
    _install_api_key_auth(app, engine_api_key())
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = svc

    # ── Basics ──────────────────────────────────────────────────────

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "service": "hyper_engine", "sessions": len(svc._current)}  # noqa: SLF001

    @app.get("/tools")
    def list_tools() -> dict:
        return svc.list_tools()

    # ── Datasets ────────────────────────────────────────────────────

    @app.get("/datasets")
    def list_datasets(request: Request, scope: str = "all") -> dict:
        return svc.list_datasets(_get_user_id(request), scope)

    # ── Sessions ────────────────────────────────────────────────────

    @app.get("/sessions")
    def list_sessions(request: Request) -> dict:
        states = svc.list_sessions(_get_user_id(request))
        return {"success": True, "sessions": [s.to_dict() for s in states]}

    @app.post("/sessions/{session_id}")
    def create_session(session_id: str, request: Request, name: str = "") -> dict:
        state = svc.ensure_session(_get_user_id(request), session_id, name)
        return {"success": True, "session_id": state.session_id, "version": state.version}

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str, request: Request) -> dict:
        return svc.delete_session(_get_user_id(request), session_id)

    # ── Hypergraph ──────────────────────────────────────────────────

    @app.post("/sessions/{session_id}/hypergraph/load_text")
    async def load_hypergraph_text(session_id: str, req: LoadHypergraphTextReq, request: Request) -> dict:
        return await svc.load_from_text(
            _get_user_id(request), session_id, req.hyperedge_text, req.name
        )

    @app.post("/sessions/{session_id}/hypergraph/clear")
    async def clear_hypergraph(session_id: str, request: Request) -> dict:
        return await svc.clear_hypergraph(_get_user_id(request), session_id)

    @app.get("/sessions/{session_id}/hypergraph/info")
    async def hypergraph_info(session_id: str, request: Request) -> dict:
        return await svc.execute_tool(_get_user_id(request), session_id, "get_hypergraph_info", {})

    @app.get("/sessions/{session_id}/hypergraph/document")
    async def hypergraph_document(session_id: str, request: Request) -> dict:
        user_id = _get_user_id(request)
        hg = await svc.get_hypergraph(user_id, session_id)
        state = svc.sessions.get(user_id, session_id)
        version = state.version if state else 0
        return svc.document(hg, session_id, version)

    # ── Tools ───────────────────────────────────────────────────────

    @app.post("/sessions/{session_id}/tools/{tool_name}")
    async def execute_tool(
        session_id: str, tool_name: str, req: ToolInvokeReq, request: Request
    ) -> dict:
        arguments = req.arguments or {}
        if not isinstance(arguments, dict):
            return {"success": False, "error": "arguments 必须为对象"}
        return await svc.execute_tool(_get_user_id(request), session_id, tool_name, arguments)

    # ── Async jobs ──────────────────────────────────────────────────

    @app.get("/sessions/{session_id}/jobs/{job_id}")
    def job_status(session_id: str, job_id: str, request: Request) -> dict:
        return svc.job_status(_get_user_id(request), session_id, job_id)

    @app.get("/sessions/{session_id}/jobs/{job_id}/progress")
    def job_progress(
        session_id: str, job_id: str, request: Request, after_seq: int = 0, limit: int = 200
    ) -> dict:
        return svc.job_progress(_get_user_id(request), session_id, job_id, after_seq, limit)

    @app.post("/sessions/{session_id}/jobs/{job_id}/cancel")
    def cancel_job(session_id: str, job_id: str, request: Request) -> dict:
        return svc.cancel_job(_get_user_id(request), session_id, job_id)

    return app
