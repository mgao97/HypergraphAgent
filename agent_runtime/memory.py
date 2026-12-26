"""Lightweight conversational memory (short-term).

It does one thing only: maintain the message sequence of the current session so the Agent can assemble context on each turn.
- In-memory first: purely in-memory by default, lost when the process exits;
- Optional persistence: when ``path`` is given, read and write a single JSON file to restore the session across processes;
- Window trimming: when ``max_messages`` is exceeded, discard the oldest messages (keeping the system prompt is handled by the Agent side).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


class ConversationMemory:
    def __init__(self, *, path: Optional[Path] = None, max_messages: int = 40) -> None:
        self.path = Path(path) if path else None
        self.max_messages = max(2, int(max_messages))
        self._messages: List[dict] = []

    # ── Read/write ──────────────────────────────────────────────────

    def add(self, role: str, content: str, **extra: Any) -> dict:
        message: Dict[str, Any] = {"role": role, "content": content}
        for key, value in extra.items():
            if value is not None:
                message[key] = value
        self._messages.append(message)
        self._trim()
        return message

    def messages(self) -> List[dict]:
        return [dict(m) for m in self._messages]

    def reset(self) -> None:
        self._messages = []

    @property
    def size(self) -> int:
        return len(self._messages)

    def _trim(self) -> None:
        if len(self._messages) > self.max_messages:
            overflow = len(self._messages) - self.max_messages
            self._messages = self._messages[overflow:]

    # ── Persistence (optional)───────────────────────────────────────

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._messages, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load(self) -> List[dict]:
        if not self.path or not self.path.exists():
            return self.messages()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return self.messages()
        if isinstance(data, list):
            self._messages = [m for m in data if isinstance(m, dict)]
            self._trim()
        return self.messages()
