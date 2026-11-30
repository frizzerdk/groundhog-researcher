"""The run: one task, one record, one set of run settings.

`Run` is the referee. It owns the attempt history, the measurement store and
the learnings store, enforces the working-stage cap, seals test readings, and
gives every producer the same attempt steps: start -> work -> commit or abort.
The loop, the CLI and agent tools all call these steps; none is special.
"""

from __future__ import annotations

import fnmatch
import json
import random
import shutil
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from groundhog.base.history import DONE, FAILED, Attempt, AttemptHistory, Commit
from groundhog.base.measurement import Measurement
from groundhog.base.task import Task
from groundhog.core.evaluate import (SubprocessRunner, StageOutcome, candidate_files, is_candidate,
                                     run_ladder)
from groundhog.core.fingerprint import machine
from groundhog.core.githistory import RECORD_DIR, GitHistory
from groundhog.core.measurements import FileMeasurementStore, new_id
from groundhog.core.learnings import IdeaGraph
from groundhog.core.records import AttemptLog
from groundhog.core.util import atomic_write, now_iso
from groundhog.core.views import Views

DEFAULT_IGNORE = ("__pycache__/*", "*/__pycache__/*", "*.pyc", ".gh/*", ".venv/*", "*/.venv/*",
                  "node_modules/*", "*/node_modules/*", ".git/*", ".claude/*", ".pytest_cache/*")
CORE_DIRECTION = "core_direction.md"


class GateError(ValueError):
    """The workspace files fail a gate, so the attempt cannot close as done."""


class CapError(PermissionError):
    """A stage above the working stage was asked for by a steering caller."""


@dataclass
class Visibility:
    """Who sees what, per run. By default nothing that steers sees sealed (test) readings."""

    steering_sees_sealed: bool = False


@dataclass
class RunSettings:
    working_stage: Optional[str] = None
    seed: int = 0
    visibility: Visibility = field(default_factory=Visibility)
    commit_measure: bool = True
    max_git_bytes: int = 5_000_000


class Run:
    def __init__(self, task: Task, path: Path | str = ".", working_stage: Optional[str] = None,
                 seed: int = 0, visibility: Optional[Visibility] = None, runner: Any = None,
                 history: Optional[AttemptHistory] = None, commit_measure: bool = True,
                 listeners: Sequence[Callable[[dict], None]] = ()):
        self.task = task
        self.path = Path(path).resolve()
        self.root = self.path / ".groundhog"
        stored = self._stored()
        self.settings = RunSettings(
            working_stage=working_stage or stored.get("working_stage") or task.stages[0].name,
            seed=seed, visibility=visibility or Visibility(), commit_measure=commit_measure)
        self._check_working(self.settings.working_stage)
        if working_stage and working_stage != stored.get("working_stage"):
            self._store()
        self.history = history or GitHistory(self.root, self.settings.max_git_bytes)
        self.store = FileMeasurementStore(self.root / "measurements")
        self.learnings = IdeaGraph(self)
        self.runner = runner or SubprocessRunner()
        self.listeners = list(listeners)
        self.inflight = self.root / "inflight"

    @property
    def working_stage(self) -> str:
        return self.settings.working_stage

    def raise_working_stage(self, stage: str) -> None:
        """A driver action: iterate on a more expensive stage from now on."""
        self._check_working(stage)
        self.settings.working_stage = stage
        self._store()

    def _check_working(self, stage: str) -> None:
        if self.task.is_test_stage(stage) and not self.settings.visibility.steering_sees_sealed:
            raise ValueError(f"stage {stage!r} runs on a test split, so it cannot be the working stage "
                             f"(drafts would show test readings to the agent)")

    def _stored(self) -> dict:
        p = self.root / "run.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def _store(self) -> None:
        atomic_write(self.root / "run.json", json.dumps(
            {**self._stored(), "task": self.task.name, "working_stage": self.working_stage}, indent=1))

    def is_sealed_stage(self, stage: str) -> bool:
        return self.task.is_test_stage(stage)

    def views(self, steering: bool = True) -> Views:
        sees = not steering or self.settings.visibility.steering_sees_sealed
        return Views(self.task, self.history, self.store, include_sealed=sees)

    def _capped(self, stages: Sequence[str], steering: bool) -> None:
        cap = self.task.stage_index(self.working_stage)
        for s in stages:
            if steering and self.task.stage_index(s) > cap:
                raise CapError(f"stage {s!r} is above the working stage {self.working_stage!r}")

    # -- attempt steps ------------------------------------------------------

    def start(self, parent: Optional[str] = None, producer: str = "manual", name: str = "",
              fresh: Optional[bool] = None, meta: Optional[Mapping[str, Any]] = None) -> "Workspace":
        parent_attempt = self.history.get(parent) if parent else None
        label = f"{now_iso().replace(':', '').replace('-', '')[:15]}-{uuid.uuid4().hex[:6]}"
        path = self.history.open_workspace(parent_attempt.id if parent_attempt else None, label)
        if parent_attempt is None:
            for rel, text in self.task.seed_files.items():
                target = path / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_text(text, encoding="utf-8", newline="\n")
        state = {
            "label": label, "parent": parent_attempt.id if parent_attempt else None,
            "producer": producer, "name": name, "started": now_iso(),
            "fresh": parent_attempt is None if fresh is None else fresh,
            "parent_direction": parent_attempt.core_direction if parent_attempt else "",
            "meta": dict(meta or {}),
        }
        atomic_write(self.inflight / label / "state.json", json.dumps(state, indent=1))
        ws = Workspace(self, label, path, state)
        ws.log.log("attempt_start", {"parent": state["parent"], "producer": producer, "name": name})
        return ws

    def workspace(self, label: str) -> "Workspace":
        state = json.loads((self.inflight / label / "state.json").read_text(encoding="utf-8"))
        return Workspace(self, label, self.history.work_dir / label, state)

    def open_workspaces(self) -> list["Workspace"]:
        if not self.inflight.exists():
            return []
        return [self.workspace(p.name) for p in sorted(self.inflight.iterdir())
                if (p / "state.json").exists()]

    # -- measuring ----------------------------------------------------------

    def measure(self, attempt: str, through: Optional[str] = None, stages: Optional[Sequence[str]] = None,
                seed: Optional[int] = None, steering: bool = True, taken_by: str = "") -> list[Measurement]:
        """Take measurements of a committed attempt. Appends; never replaces."""
        a = self.history.get(attempt)
        through = through or self.working_stage
        names = list(stages) if stages else [s.name for s in self.task.ladder(through)]
        self._capped(names, steering)
        seed = self.settings.seed if seed is None else seed
        tmp = self.root / "tmp" / f"measure-{uuid.uuid4().hex[:8]}"
        try:
            self.history.materialize(a.id, tmp)
            outcomes = run_ladder(self.task, tmp, through=names[-1], seed=seed, runner=self.runner,
                                  stages=names)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        out = []
        for o in outcomes:
            m = self._to_measurement(a.id, o, taken_by)
            self.store.add(m)
            out.append(m)
        return out

    def _to_measurement(self, attempt_id: str, o: StageOutcome, taken_by: str) -> Measurement:
        return Measurement(
            id=new_id("m"), attempt=attempt_id, protocol=o.protocol, readings=o.readings,
            errors=tuple(o.errors), seed=o.seed, machine=machine(),
            sealed=self.is_sealed_stage(o.stage), taken_by=taken_by, started=o.started,
            seconds=o.seconds, detail=o.detail)

    def is_sealed_measurement(self, mid: str) -> bool:
        return any(m.id == mid and m.sealed for m in self.store.all(include_sealed=True))

    def toolkit(self, **extra: Any):
        from groundhog.core.toolkit import Toolkit
        return Toolkit(run=self, **extra)


class Workspace:
    """One in-flight attempt. Everything happens inside `path` until commit or abort.

    A workspace whose work stopped early (timeout, crash) is held open, with the
    reason, instead of being committed. Close it once its files pass the gates,
    continue the work in it, or abort it.
    """

    def __init__(self, run: Run, label: str, path: Path, state: dict):
        self.run = run
        self.label = label
        self.path = Path(path)
        self.state = state
        self.dir = run.inflight / label
        self.log = AttemptLog(self.dir / "log.jsonl", run.listeners)
        self.closed = False

    @property
    def parent(self) -> Optional[str]:
        return self.state["parent"]

    @property
    def producer(self) -> str:
        return self.state["producer"]

    @property
    def fresh(self) -> bool:
        return bool(self.state["fresh"])

    def set_meta(self, **kv: Any) -> None:
        self.state["meta"].update(kv)
        atomic_write(self.dir / "state.json", json.dumps(self.state, indent=1, default=repr))

    def note(self, text: str) -> None:
        """The attempt's own report: what it tried, what it saw, what it thinks."""
        self.log.log("note", {"text": text})

    def declare_new_direction(self, reason: str) -> None:
        """Mark a deliberate change of the inherited core direction."""
        self.state["direction_change"] = reason
        atomic_write(self.dir / "state.json", json.dumps(self.state, indent=1, default=repr))

    def hold(self, reason: str) -> None:
        """Leave the attempt open: its work stopped before it was ready to commit."""
        self.state["held"] = {"reason": reason, "at": now_iso()}
        atomic_write(self.dir / "state.json", json.dumps(self.state, indent=1, default=repr))
        self.log.log("held", {"reason": reason})

    @property
    def held(self) -> str:
        return (self.state.get("held") or {}).get("reason", "")

    def close(self, name: Optional[str] = None, measure: Optional[bool] = None) -> Attempt:
        """Commit as done if the current files pass the gates; otherwise stay open."""
        from groundhog.core.gates import check_gates

        gate = check_gates(self, self.candidate_files())
        if gate.failure:
            raise GateError(gate.failure)
        return self.commit(name=name, measure=measure)

    def core_direction(self) -> str:
        p = self.path / CORE_DIRECTION
        return p.read_text(encoding="utf-8").strip() if p.exists() else ""

    def candidate_files(self) -> list[str]:
        return candidate_files(self.run.task, self.path)

    def evaluate(self, through: Optional[str] = None, seed: Optional[int] = None) -> list[StageOutcome]:
        """Evaluate the draft. Draft readings go to the attempt log, not the measurement store."""
        through = through or self.run.working_stage
        self.run._capped([s.name for s in self.run.task.ladder(through)], steering=True)
        outcomes = run_ladder(self.run.task, self.path, through=through,
                              seed=self.run.settings.seed if seed is None else seed,
                              runner=self.run.runner)
        self.log.log("draft_eval", {"through": through, "stages": [
            {"stage": o.stage, "readings": {k: r.value for k, r in o.readings.items()},
             "errors": list(o.errors)[:1], "seconds": round(o.seconds, 2)} for o in outcomes]})
        return outcomes

    def _files_to_commit(self) -> list[str]:
        ignore = DEFAULT_IGNORE + tuple(self.run.task.ignore)
        out = []
        for p in self.path.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(self.path).as_posix()
            if rel.startswith(RECORD_DIR + "/") or any(fnmatch.fnmatch(rel, ig) for ig in ignore):
                continue
            out.append(rel)
        return sorted(out)

    def commit(self, status: str = DONE, failure: str = "", name: Optional[str] = None,
               measure: Optional[bool] = None, cost_usd: Optional[float] = None) -> Attempt:
        from groundhog.core.gates import check_gates

        if self.closed:
            raise RuntimeError("workspace already closed")
        files = self._files_to_commit()
        gate = check_gates(self, [f for f in files if is_candidate(self.run.task, f)])
        flags = list(gate.flags)
        if gate.failure and status == DONE:
            status, failure = FAILED, gate.failure
        self.log.log("gates", {"failure": gate.failure, "flags": flags})
        cost = self.log.total_cost() if cost_usd is None else cost_usd
        meta = {**self.state.get("meta", {}), "label": self.label, "started": self.state["started"]}
        if self.state.get("direction_change"):
            meta["direction_change"] = self.state["direction_change"]
        record = self.path / RECORD_DIR
        shutil.rmtree(record, ignore_errors=True)
        record.mkdir()
        kept = [p.name for p in self.dir.iterdir() if p.is_file() and p.name != "state.json"]
        for fname in kept:
            shutil.copyfile(self.dir / fname, record / fname)
        files += [f"{RECORD_DIR}/{n}" for n in kept]
        attempt = self.run.history.commit(
            self.path, self.parent,
            Commit(name=name or self.state.get("name") or self.producer, status=status,
                   producer=self.producer, core_direction=self.core_direction(), failure=failure,
                   flags=flags, cost_usd=cost, meta=meta),
            [Path(f) for f in files])
        self._close()
        self.run.learnings.add_attempt(attempt)
        do_measure = self.run.settings.commit_measure if measure is None else measure
        if do_measure and status == DONE:
            self.run.measure(attempt.id, taken_by="commit")
        return attempt

    def abort(self, reason: str = "") -> None:
        self._close()

    def _close(self) -> None:
        self.closed = True
        shutil.rmtree(self.dir, ignore_errors=True)
        try:
            self.run.history.discard_workspace(self.path)
        except OSError as e:
            print(f"groundhog: workspace left on disk: {e}", file=sys.stderr)


def pick_weighted(items: Sequence[tuple[Any, float]], rng: random.Random) -> Any:
    total = sum(w for _, w in items)
    x = rng.uniform(0, total)
    for item, w in items:
        x -= w
        if x <= 0:
            return item
    return items[-1][0]
