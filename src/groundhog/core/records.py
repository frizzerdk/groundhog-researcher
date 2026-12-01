"""The attempt log: every event while one attempt is made, the attempt's own
notes included. It reports what the attempt did, saw and thought; it holds no
conclusions about other attempts.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from groundhog.core.util import append_line, now_iso


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


class AttemptLog:
    """Append-only event log for one in-flight attempt."""

    def __init__(self, path: Path, listeners: Sequence[Callable[[dict], None]] = ()):
        self.path = Path(path)
        self.listeners = list(listeners)
        self._lock = threading.Lock()

    def log(self, kind: str, payload: Optional[Mapping[str, Any]] = None, cost_usd: float = 0.0,
            **extra: Any) -> dict:
        event = {"at": now_iso(), "kind": kind, "payload": dict(payload or {}), **extra}
        if cost_usd:
            event["cost_usd"] = cost_usd
        with self._lock:
            append_line(self.path, json.dumps(event, default=repr))
        for fn in self.listeners:
            try:
                fn(event)
            except Exception:
                pass
        return event

    def events(self) -> list[dict]:
        return _read_jsonl(self.path)

    def total_cost(self) -> float:
        return sum(float(e.get("cost_usd", 0.0)) for e in self.events())
