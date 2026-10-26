"""Per-attempt records (attempt log, ledger) and the run's learnings store.

The attempt log is the process: every event while the attempt is made. The
ledger is the attempt's own account: what was tried, what was seen, which
measurements were used. Neither holds conclusions about other attempts.
Learnings are run-level meta-knowledge condensed from ledgers; each learning
cites the ledger entries it rests on.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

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


class Ledger:
    """The attempt's account of itself. `used` may cite open measurements only."""

    KINDS = ("tried", "saw", "used", "note")

    def __init__(self, path: Path, is_sealed: Callable[[str], bool] = lambda _id: False):
        self.path = Path(path)
        self._is_sealed = is_sealed

    def add(self, kind: str, text: str = "", measurements: Iterable[str] = (), **extra: Any) -> dict:
        if kind not in self.KINDS:
            raise ValueError(f"ledger kind must be one of {self.KINDS}")
        ids = list(measurements)
        sealed = [i for i in ids if self._is_sealed(i)]
        if sealed:
            raise PermissionError(f"ledger may not cite sealed measurements: {sealed}")
        entry = {"n": len(self.entries()) + 1, "at": now_iso(), "kind": kind, "text": text,
                 "measurements": ids, **extra}
        append_line(self.path, json.dumps(entry, default=repr))
        return entry

    def tried(self, text: str, **kw: Any) -> dict:
        return self.add("tried", text, **kw)

    def saw(self, text: str, measurements: Iterable[str] = (), **kw: Any) -> dict:
        return self.add("saw", text, measurements, **kw)

    def used(self, measurements: Iterable[str], text: str = "", **kw: Any) -> dict:
        return self.add("used", text, measurements, **kw)

    def entries(self) -> list[dict]:
        return _read_jsonl(self.path)


@dataclass
class Learning:
    id: str
    text: str
    cites: Sequence[Mapping[str, Any]] = ()
    tags: Sequence[str] = ()
    by: str = ""
    at: str = ""
    history: list = field(default_factory=list)


class LearningsStore:
    """Event-sourced learnings: add, revise, retract. The current set is derived."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / "learnings.jsonl"

    def _op(self, op: str, **fields: Any) -> dict:
        event = {"op": op, "at": now_iso(), **fields}
        append_line(self.path, json.dumps(event, default=repr))
        return event

    def add(self, text: str, cites: Sequence[Mapping[str, Any]] = (), tags: Sequence[str] = (),
            by: str = "") -> str:
        lid = "L" + uuid.uuid4().hex[:8]
        self._op("add", id=lid, text=text, cites=list(cites), tags=list(tags), by=by)
        return lid

    def revise(self, lid: str, text: str, cites: Sequence[Mapping[str, Any]] = (), by: str = "",
               reason: str = "") -> None:
        self._op("revise", id=lid, text=text, cites=list(cites), by=by, reason=reason)

    def retract(self, lid: str, reason: str, by: str = "") -> None:
        self._op("retract", id=lid, reason=reason, by=by)

    def mark(self, name: str, **fields: Any) -> None:
        """A bookkeeping marker, e.g. how far a condensing pass has read."""
        self._op("mark", name=name, **fields)

    def events(self) -> list[dict]:
        return _read_jsonl(self.path)

    def last_mark(self, name: str) -> Optional[dict]:
        marks = [e for e in self.events() if e["op"] == "mark" and e.get("name") == name]
        return marks[-1] if marks else None

    def current(self) -> list[Learning]:
        items: dict[str, Learning] = {}
        for e in self.events():
            op, lid = e["op"], e.get("id")
            if op == "add":
                items[lid] = Learning(lid, e["text"], e.get("cites", ()), e.get("tags", ()),
                                      e.get("by", ""), e["at"], [e])
            elif op == "revise" and lid in items:
                cur = items[lid]
                cur.history.append(e)
                cur.text = e["text"]
                cur.cites = list(cur.cites) + list(e.get("cites", ()))
                cur.at = e["at"]
            elif op == "retract":
                items.pop(lid, None)
        return list(items.values())

    def render(self, limit: Optional[int] = None) -> str:
        items = self.current()
        if limit is not None:
            items = items[-limit:]
        if not items:
            return "(no learnings yet)"
        return "\n".join(f"- [{l.id}] {l.text}" for l in items)
