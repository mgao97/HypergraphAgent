"""Asynchronous job management.

Long-running tools (hypergraph construction, GNN training, large-scale algorithms) are submitted as "jobs":
- ``submit`` returns job_id immediately; actual execution runs in a background asyncio.Task;
- progress is continuously written to JobProgressStore through the callback injected via ``_progress_kwarg``;
- readers use ``status`` / ``read_progress`` to fetch the terminal state and incremental progress.

This module deliberately avoids execution_host / isolated processes, staying lightweight and local-first.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable, Dict, List, Optional

from hyper_engine.job_progress import JobProgressStore


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


async def run_sync(fn: Callable[..., Any], *args, **kwargs) -> Any:
    """Run a synchronous function in the default thread pool to avoid blocking the event loop."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: fn(*args, **kwargs))


@dataclass
class Job:
    job_id: str
    session_id: str
    tool_name: str
    user_id: str = ""
    status: str = "queued"  # queued|running|done|failed|cancelled|cancelling
    progress: float = 0.0
    message: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)
    result: Any = None
    created_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class JobManager:
    def __init__(self, *, progress_root=None) -> None:
        self._jobs: Dict[str, Job] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        self._cancel_signals: Dict[str, asyncio.Event] = {}
        self._pending_progress: Dict[str, List[Dict[str, Any]]] = {}
        self._progress_history: Dict[str, List[Dict[str, Any]]] = {}
        self._progress_lock = threading.RLock()
        self._progress_store = JobProgressStore(progress_root) if progress_root is not None else None

    # ── Submission ──────────────────────────────────────────────────

    async def submit(
        self,
        session_id: str,
        tool_name: str,
        fn: Callable[..., Awaitable[Any] | Any],
        *args,
        **kwargs,
    ) -> str:
        job_id = kwargs.pop("_job_id", None) or uuid.uuid4().hex
        user_id = kwargs.pop("_user_id", "")
        progress_kwarg = kwargs.pop("_progress_kwarg", None)
        cancel_kwarg = kwargs.pop("_cancel_kwarg", None)

        job = Job(job_id=job_id, session_id=session_id, tool_name=tool_name, user_id=user_id)
        self._jobs[job_id] = job
        signal = self._cancel_signals[job_id] = asyncio.Event()
        if cancel_kwarg:
            kwargs[str(cancel_kwarg)] = signal
        if progress_kwarg:
            kwargs[str(progress_kwarg)] = self._make_progress_callback(job)

        self._tasks[job_id] = asyncio.create_task(self._runner(job, signal, fn, args, kwargs))
        return job_id

    async def _runner(self, job: Job, signal: asyncio.Event, fn, args, kwargs) -> None:
        try:
            if signal.is_set():
                raise asyncio.CancelledError()
            job.status = "running"
            job.message = "running"
            if inspect.iscoroutinefunction(fn):
                result = await fn(*args, **kwargs)
            else:
                result = await run_sync(fn, *args, **kwargs)
            if signal.is_set():
                job.status, job.message = "cancelled", "cancelled"
                return
            job.result = result
            if isinstance(result, dict) and result.get("success") is False:
                job.status, job.message = "failed", str(result.get("error") or "job failed")
            else:
                job.progress, job.status, job.message = 1.0, "done", "completed"
        except asyncio.CancelledError:
            job.status, job.message = "cancelled", "cancelled"
        except Exception as exc:  # noqa: BLE001 - job failures must be reported back to the caller
            job.status = "cancelled" if signal.is_set() else "failed"
            job.message = "cancelled" if signal.is_set() else str(exc)

    # ── Progress ────────────────────────────────────────────────────

    def _make_progress_callback(self, job: Job) -> Callable[[dict], None]:
        def _callback(update: dict) -> None:
            if not isinstance(update, dict):
                return
            row = copy.deepcopy(update)
            with self._progress_lock:
                if job.status in ("done", "failed", "cancelled"):
                    return
                if self._progress_store is not None:
                    sequence = self._progress_store.append(
                        job.job_id, row, user_id=job.user_id, session_id=job.session_id
                    )
                else:
                    history = self._progress_history.setdefault(job.job_id, [])
                    sequence = len(history) + 1
                    history.append({**row, "progress_seq": sequence})
                row["progress_seq"] = sequence
                progress = row.get("progress")
                if isinstance(progress, (int, float)):
                    job.progress = max(0.0, min(1.0, float(progress)))
                if row.get("message") is not None:
                    job.message = str(row["message"])
                job.detail = row
                updates = self._pending_progress.setdefault(job.job_id, [])
                updates.append(copy.deepcopy(row))
                del updates[:-100]

        return _callback

    def read_progress(self, job_id: str, *, after_seq: int = 0, limit: int = 200) -> dict:
        if not isinstance(after_seq, int) or after_seq < 0:
            raise ValueError("after_seq 必须为非负整数")
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit 必须介于 1 与 1000 之间")
        with self._progress_lock:
            if self._progress_store is not None:
                return self._progress_store.read(job_id, after_seq, limit)
            rows = self._progress_history.get(job_id, [])[after_seq : after_seq + limit + 1]
            page = copy.deepcopy(rows[:limit])
            return {
                "progress_updates": page,
                "progress_cursor": page[-1]["progress_seq"] if page else after_seq,
                "progress_has_more": len(rows) > limit,
            }

    def drain_pending_progress(self, job_id: str) -> List[Dict[str, Any]]:
        with self._progress_lock:
            return self._pending_progress.pop(job_id, [])

    def progress_status(self, job: Job, *, after_seq: Optional[int] = None, limit: int = 200) -> dict:
        with self._progress_lock:
            page = (
                self.read_progress(job.job_id, after_seq=after_seq, limit=limit)
                if after_seq is not None
                else {"progress_updates": self.drain_pending_progress(job.job_id)}
            )
            return {"success": True, "job": job.to_dict(), **page}

    # ── Queries / cancellation ──────────────────────────────────────

    def status(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def owned(self, job_id: str, session_id: str, user_id: str) -> Optional[Job]:
        job = self._jobs.get(job_id)
        if job and job.session_id == session_id and job.user_id == user_id:
            return job
        return None

    def list_jobs(self, session_id: str) -> List[Job]:
        return [j for j in self._jobs.values() if j.session_id == session_id]

    def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        task = self._tasks.get(job_id)
        if job is None or task is None:
            return False
        if task.done() or self._cancel_signals[job_id].is_set():
            return True
        self._cancel_signals[job_id].set()
        job.status, job.message = "cancelling", "cancelling"
        task.cancel()
        return True

    async def wait(self, job_id: str) -> None:
        task = self._tasks.get(job_id)
        if task:
            await asyncio.gather(asyncio.shield(task), return_exceptions=True)

    async def wait_terminal(self, job_id: str, *, timeout: Optional[float] = None) -> Optional[Job]:
        """Wait for the job to reach a terminal state and return the Job (for transparent polling by the tool layer)."""
        task = self._tasks.get(job_id)
        if task:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            except asyncio.TimeoutError:
                return self._jobs.get(job_id)
        return self._jobs.get(job_id)

    def delete_progress(self, session_id: str, user_id: str) -> None:
        with self._progress_lock:
            if self._progress_store is not None:
                self._progress_store.delete_session(session_id, user_id)
            for job in self._jobs.values():
                if (job.user_id, job.session_id) == (user_id, session_id):
                    self._pending_progress.pop(job.job_id, None)
                    self._progress_history.pop(job.job_id, None)
