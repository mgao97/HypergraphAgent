"""Hyper Engine service layer.

Centralizes business logic: session/hypergraph lifecycle, tool dispatch, datasets, and asynchronous jobs.
Both the HTTP routes (app.py) and the MCP layer only call methods here.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from hyper_engine import paths
from hyper_engine.build import hypergraph_from_edge_text
from hyper_engine.codec import hypergraph_to_document
from hyper_engine.dataset_registry import DatasetRegistry
from hyper_engine.env import ensure_data_layout, job_progress_db
from hyper_engine.hypergraph_data import HyperGraphData
from hyper_engine.job_manager import JobManager
from hyper_engine.session import SessionState, SessionStore
from hyper_engine.tool_catalog import get_tools, tools_by_category
from hyper_engine.tool_execution import dispatch_compute
from hyper_ml.datasets import list_builtin, register_builtin_datasets
from hyper_ml.module import HyperGraphMLModule


def _session_key(user_id: str, session_id: str) -> str:
    return f"{user_id}::{session_id}"


class HyperEngineService:
    def __init__(
        self,
        *,
        session_store: Optional[SessionStore] = None,
        registry: Optional[DatasetRegistry] = None,
        job_manager: Optional[JobManager] = None,
    ) -> None:
        ensure_data_layout()
        self.sessions = session_store or SessionStore()
        self.registry = registry or DatasetRegistry()
        self.jobs = job_manager or JobManager(progress_root=job_progress_db().parent)
        self.ml = HyperGraphMLModule()
        # Register built-in hypergraph datasets in the global scope on first startup (idempotent)
        try:
            register_builtin_datasets(self.registry)
        except Exception:  # noqa: BLE001 - dataset seeding failure must not block service startup
            pass
        # In-memory cache of current session hypergraphs, key = user_id::session_id
        self._current: Dict[str, HyperGraphData] = {}

    # ── Sessions ────────────────────────────────────────────────────

    def ensure_session(self, user_id: str, session_id: str, name: str = "") -> SessionState:
        return self.sessions.ensure(user_id, session_id, name)

    def list_sessions(self, user_id: str) -> List[SessionState]:
        return self.sessions.list_sessions(user_id)

    def delete_session(self, user_id: str, session_id: str) -> dict:
        self._current.pop(_session_key(user_id, session_id), None)
        self.jobs.delete_progress(session_id, user_id)
        removed = self.sessions.delete(user_id, session_id)
        return {"success": True, "session_id": session_id, "removed": removed}

    # ── Hypergraph ──────────────────────────────────────────────────

    async def get_hypergraph(self, user_id: str, session_id: str) -> Optional[HyperGraphData]:
        key = _session_key(user_id, session_id)
        if key not in self._current:
            hg = await self.sessions.load_hypergraph(user_id, session_id)
            if hg is not None:
                self._current[key] = hg
        return self._current.get(key)

    async def set_hypergraph(
        self, user_id: str, session_id: str, hypergraph: Optional[HyperGraphData]
    ) -> SessionState:
        key = _session_key(user_id, session_id)
        if hypergraph is None:
            self._current.pop(key, None)
        else:
            self._current[key] = hypergraph
        return await self.sessions.save_hypergraph(user_id, session_id, hypergraph)

    async def load_from_text(
        self, user_id: str, session_id: str, hyperedge_text: str, name: str = ""
    ) -> dict:
        hg = hypergraph_from_edge_text(hyperedge_text, name=name)
        state = await self.set_hypergraph(user_id, session_id, hg)
        return {
            "success": True,
            "session_id": session_id,
            "version": state.version,
            "num_nodes": hg.num_nodes,
            "num_hyperedges": hg.num_hyperedges,
        }

    async def clear_hypergraph(self, user_id: str, session_id: str) -> dict:
        state = await self.set_hypergraph(user_id, session_id, None)
        return {"success": True, "session_id": session_id, "version": state.version}

    # ── Datasets ────────────────────────────────────────────────────

    def list_datasets(self, user_id: str, scope: str = "all") -> dict:
        items: List[dict] = []
        if scope in ("global", "all"):
            items += [e.to_dict() for e in self.registry.list_datasets("global")]
        if scope in ("user", "all"):
            items += [e.to_dict() for e in self.registry.list_datasets("user", user_id)]
        return {"success": True, "datasets": items}

    async def load_dataset(
        self, user_id: str, session_id: str, dataset_id: str, scope: str = "global"
    ) -> dict:
        owner = user_id if scope == "user" else None
        hg = self.registry.load(dataset_id, scope=scope, user_id=owner)
        state = await self.set_hypergraph(user_id, session_id, hg)
        return {
            "success": True,
            "dataset_id": dataset_id,
            "version": state.version,
            "num_nodes": hg.num_nodes,
            "num_hyperedges": hg.num_hyperedges,
        }

    # ── Tools ───────────────────────────────────────────────────────

    @staticmethod
    def list_tools() -> dict:
        return {
            "success": True,
            "tools": get_tools(),
            "by_category": {k: len(v) for k, v in tools_by_category().items()},
        }

    async def execute_tool(
        self, user_id: str, session_id: str, tool_name: str, arguments: Dict[str, Any]
    ) -> dict:
        arguments = arguments or {}
        self.ensure_session(user_id, session_id)

        if tool_name == "load_hypergraph":
            return await self.load_from_text(
                user_id,
                session_id,
                str(arguments.get("hyperedge_text", "")),
                str(arguments.get("name", "")),
            )
        if tool_name == "clear_hypergraph":
            return await self.clear_hypergraph(user_id, session_id)
        if tool_name == "load_dataset":
            return await self.load_dataset(
                user_id,
                session_id,
                str(arguments.get("dataset_id", "")),
                str(arguments.get("scope", "global")),
            )
        if tool_name == "list_datasets":
            return self.list_datasets(user_id, str(arguments.get("scope", "all")))
        if tool_name == "list_builtin_datasets":
            return {"success": True, "datasets": list_builtin()}

        # ── Hypergraph ML tools ───────────────────────────────────
        if tool_name == "train_hypergraph_model":
            return await self.train_model(user_id, session_id, arguments)
        if tool_name == "infer_hypergraph_model":
            hg = await self.get_hypergraph(user_id, session_id)
            if hg is None:
                return {"success": False, "error": "当前会话没有超图，请先加载超图"}
            return self.ml.infer(user_id, hg, arguments)
        if tool_name == "list_models":
            return self.ml.list_models(user_id)
        if tool_name == "delete_model":
            return self.ml.delete_model(user_id, str(arguments.get("model_id", "")))

        hg = await self.get_hypergraph(user_id, session_id)
        return dispatch_compute(tool_name, hg, arguments)

    # ── Hypergraph machine learning (async training) ────────────────

    async def train_model(
        self, user_id: str, session_id: str, arguments: Dict[str, Any]
    ) -> dict:
        """Submit node classification training as an asynchronous job."""
        hg = await self.get_hypergraph(user_id, session_id)
        if hg is None:
            return {"success": False, "error": "当前会话没有超图，请先加载超图"}
        if hg.node_label is None:
            return {
                "success": False,
                "error": "当前超图没有 node_label，无法训练节点分类模型。"
                "请加载带标签的数据集（如内置 hypergraph-small）。",
            }
        job_id = await self.jobs.submit(
            session_id,
            "train_hypergraph_model",
            self.ml.train,
            user_id,
            hg,
            arguments or {},
            _user_id=user_id,
            _progress_kwarg="progress",
        )
        return {
            "success": True,
            "async": True,
            "job_id": job_id,
            "status": "queued",
            "message": "训练作业已提交。可轮询作业状态接口（GET /sessions/{sid}/jobs/{job_id}）至终态后读取 result。",
        }

    # ── Async jobs (reused by long-running tools such as ML) ─────────

    def job_status(self, user_id: str, session_id: str, job_id: str) -> dict:
        job = self.jobs.owned(job_id, session_id, user_id)
        if job is None:
            return {"success": False, "error": "作业不存在或无权访问"}
        return {"success": True, "job": job.to_dict()}

    def job_progress(
        self, user_id: str, session_id: str, job_id: str, after_seq: int = 0, limit: int = 200
    ) -> dict:
        job = self.jobs.owned(job_id, session_id, user_id)
        if job is None:
            return {"success": False, "error": "作业不存在或无权访问"}
        return self.jobs.progress_status(job, after_seq=after_seq, limit=limit)

    def cancel_job(self, user_id: str, session_id: str, job_id: str) -> dict:
        job = self.jobs.owned(job_id, session_id, user_id)
        if job is None:
            return {"success": False, "error": "作业不存在或无权访问"}
        return {"success": True, "cancelled": self.jobs.cancel(job_id)}

    # ── Snapshots ───────────────────────────────────────────────────

    @staticmethod
    def document(hg: Optional[HyperGraphData], session_id: str, version: int = 0) -> dict:
        if hg is None:
            return {
                "loaded": False,
                "session_id": session_id,
                "version": version,
                "hypergraph": None,
                "message": "尚未加载任何超图数据。",
            }
        return {
            "loaded": True,
            "session_id": session_id,
            "version": version,
            "hypergraph": hypergraph_to_document(hg),
        }
