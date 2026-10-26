"""Legitimacy gates, judged at commit. A fail-gate commits the attempt as failed;
a flag-gate annotates it. Neither blocks the record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from groundhog.core.evaluate import is_candidate
from groundhog.core.views import NO_CHANGE

if TYPE_CHECKING:
    from groundhog.core.run import Workspace


@dataclass
class GateResult:
    failure: str = ""
    flags: list = field(default_factory=list)


def check_gates(ws: "Workspace", files: Optional[list] = None) -> GateResult:
    res = GateResult()
    files = ws.candidate_files() if files is None else files
    if not files:
        res.failure = "no candidate files"
        return res
    direction = ws.core_direction()
    if ws.fresh and not direction:
        res.failure = "a fresh attempt must declare its core direction (core_direction.md)"
        return res
    inherited = ws.state.get("parent_direction", "").strip()
    if not ws.fresh and inherited and direction != inherited and not ws.state.get("direction_change"):
        res.failure = "the inherited core direction was rewritten without a declared change"
        return res
    if ws.parent and same_candidate(ws, files):
        res.flags.append(NO_CHANGE)
    return res


def same_candidate(ws: "Workspace", files: list) -> bool:
    history, task = ws.run.history, ws.run.task
    parent = sorted(f for f in history.files(ws.parent)
                    if not f.startswith(".attempt/") and is_candidate(task, f))
    if parent != sorted(files):
        return False
    return all(history.read(ws.parent, rel) == (ws.path / rel).read_bytes() for rel in files)
