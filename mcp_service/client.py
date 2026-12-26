"""Engine HTTP client (the single outbound channel shared by the MCP and Agent layers).

All upper-layer calls (MCP tools, Agent tool execution) are ultimately forwarded through this client to
HyperEngine's HTTP API, ensuring every channel behaves exactly like direct HTTP
(the same service logic).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

import httpx

from hyper_engine.env import engine_api_key
from mcp_service import config

_TERMINAL = {"done", "failed", "cancelled"}


class EngineClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = (base_url or config.engine_url()).rstrip("/")
        self.user_id = user_id or config.mcp_user_id()
        self.session_id = session_id or config.mcp_session_id()
        self.api_key = engine_api_key()
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    # ── Lifecycle ───────────────────────────────────────────────────

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "EngineClient":
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    def _headers(self) -> Dict[str, str]:
        headers = {"X-User-ID": self.user_id}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    # ── Basic operations ────────────────────────────────────────────

    async def health(self) -> dict:
        resp = await self._client.get("/health")
        resp.raise_for_status()
        return resp.json()

    async def ensure_session(self, session_id: Optional[str] = None) -> str:
        sid = session_id or self.session_id
        resp = await self._client.post(
            f"/sessions/{sid}", headers=self._headers(), params={"name": "MCP 会话"}
        )
        resp.raise_for_status()
        return sid

    async def list_tools(self) -> dict:
        resp = await self._client.get("/tools", headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    async def execute_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
        wait: bool = True,
    ) -> dict:
        """Invoke a tool; if it returns an asynchronous job, poll it to a terminal state as needed."""
        sid = await self.ensure_session(session_id)
        resp = await self._client.post(
            f"/sessions/{sid}/tools/{tool_name}",
            headers=self._headers(),
            json={"arguments": arguments or {}},
        )
        resp.raise_for_status()
        result = resp.json()
        if wait and isinstance(result, dict) and result.get("async") and result.get("job_id"):
            return await self.wait_job(str(result["job_id"]), session_id=sid)
        return result

    # ── Async jobs ──────────────────────────────────────────────────

    async def job_status(self, job_id: str, *, session_id: Optional[str] = None) -> dict:
        sid = session_id or self.session_id
        resp = await self._client.get(f"/sessions/{sid}/jobs/{job_id}", headers=self._headers())
        resp.raise_for_status()
        return resp.json()

    async def job_progress(
        self, job_id: str, *, session_id: Optional[str] = None, after_seq: int = 0, limit: int = 200
    ) -> dict:
        sid = session_id or self.session_id
        resp = await self._client.get(
            f"/sessions/{sid}/jobs/{job_id}/progress",
            headers=self._headers(),
            params={"after_seq": after_seq, "limit": limit},
        )
        resp.raise_for_status()
        return resp.json()

    async def wait_job(
        self,
        job_id: str,
        *,
        session_id: Optional[str] = None,
        timeout: Optional[float] = None,
        interval: float = 0.25,
    ) -> dict:
        """Poll a job until it reaches a terminal state and return a {success, job} structure."""
        deadline = asyncio.get_event_loop().time() + (timeout or config.job_wait_timeout())
        last: dict = {}
        while True:
            payload = await self.job_status(job_id, session_id=session_id)
            job = payload.get("job") or {}
            last = job
            if job.get("status") in _TERMINAL:
                return {
                    "success": job.get("status") == "done",
                    "job_id": job_id,
                    "status": job.get("status"),
                    "result": job.get("result"),
                    "message": job.get("message"),
                }
            if asyncio.get_event_loop().time() >= deadline:
                return {
                    "success": False,
                    "job_id": job_id,
                    "status": job.get("status", "timeout"),
                    "result": None,
                    "message": f"等待作业超时（>{timeout or config.job_wait_timeout()}s）",
                }
            await asyncio.sleep(interval)

    # ── Convenience methods ─────────────────────────────────────────

    async def load_hypergraph_text(
        self, hyperedge_text: str, *, name: str = "", session_id: Optional[str] = None
    ) -> dict:
        sid = await self.ensure_session(session_id)
        resp = await self._client.post(
            f"/sessions/{sid}/hypergraph/load_text",
            headers=self._headers(),
            json={"hyperedge_text": hyperedge_text, "name": name},
        )
        resp.raise_for_status()
        return resp.json()

    async def document(self, *, session_id: Optional[str] = None) -> dict:
        sid = session_id or self.session_id
        resp = await self._client.get(
            f"/sessions/{sid}/hypergraph/document", headers=self._headers()
        )
        resp.raise_for_status()
        return resp.json()


def dumps(payload: Any) -> str:
    """Uniform JSON text serialization (for MCP text content)."""
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)
