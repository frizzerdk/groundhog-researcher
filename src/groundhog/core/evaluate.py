"""Run the evaluation ladder on a candidate.

Stages run in order and the ladder stops at the first stage that fails. A stage
sees only the candidate files, copied into a clean directory. By default each
stage runs in a child process, so a candidate that hangs or crashes cannot take
the referee down; the in-process runner is for tests and trusted tasks.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from groundhog.base.measurement import Protocol, Reading
from groundhog.base.task import Stage, StageContext, StageFailed, Task
from groundhog.core.fingerprint import protocol_for
from groundhog.core.util import now_iso, plain, run_killable


@dataclass
class StageOutcome:
    stage: str
    protocol: Protocol
    detail: Mapping[str, Any]
    readings: Mapping[str, Reading]
    errors: Sequence[str] = ()
    seed: int = 0
    started: str = ""
    seconds: float = 0.0
    artifacts: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def readings_from(values: Mapping[str, Any], outputs: Mapping[str, Any]) -> dict:
    out = {}
    for k, v in values.items():
        if isinstance(v, Reading):
            out[k] = v
            continue
        decl = outputs.get(k)
        if decl is not None:
            out[k] = Reading(v, decl.label, decl.unit, decl.type)
        else:
            out[k] = Reading(v, k, "", _infer_type(v))
    return out


def _infer_type(v: Any) -> str:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "text"
    return "json"


def _glob_regex(pattern: str) -> re.Pattern:
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out, i = out + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        elif pattern[i] == "?":
            out, i = out + "[^/]", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


def glob_match(rel: str, pattern: str) -> bool:
    """Path-glob match on a posix relative path; `**` spans directories."""
    return bool(_glob_regex(pattern).match(rel))


def is_candidate(task: Task, rel: str) -> bool:
    return (any(glob_match(rel, p) for p in task.candidate)
            and not any(fnmatch.fnmatch(rel, ig) for ig in task.ignore))


def candidate_files(task: Task, root: Path) -> list[str]:
    root = Path(root)
    rels = (p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    return sorted(r for r in rels if not r.startswith(".attempt/") and is_candidate(task, r))


def copy_candidate(task: Task, src: Path, dest: Path) -> list[str]:
    files = candidate_files(task, src)
    for rel in files:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(src) / rel, dest / rel)
    return files


class InProcessRunner:
    def run_stage(self, task: Task, stage: Stage, candidate: Path, seed: int, workdir: Path) -> dict:
        ctx = StageContext(stage=stage, data=task.data, seed=seed, workdir=workdir,
                           settings=dict(stage.settings))
        try:
            values = stage.fn(candidate, ctx)
            return {"values": plain(dict(values or {})), "errors": []}
        except StageFailed as e:
            return {"values": plain(e.readings), "errors": [e.reason]}
        except Exception as e:
            return {"values": {}, "errors": [f"{type(e).__name__}: {e}",
                                             traceback.format_exc(limit=8)]}


class SubprocessRunner:
    """Runs one stage in `python -m groundhog.core.evalworker`. Needs `task.source`.
    memory_mb caps what the stage process may commit (see limit_memory)."""

    def __init__(self, python: Optional[str] = None, task_attr: str = "task", memory_mb: Optional[int] = None):
        self.python = python or sys.executable
        self.task_attr = task_attr
        self.memory_mb = memory_mb

    def run_stage(self, task: Task, stage: Stage, candidate: Path, seed: int, workdir: Path) -> dict:
        if task.source is None:
            return InProcessRunner().run_stage(task, stage, candidate, seed, workdir)
        out_file = workdir / "_stage_result.json"
        cmd = [self.python, "-m", "groundhog.core.evalworker", str(task.source), self.task_attr,
               stage.name, str(candidate), str(seed), str(workdir), str(out_file)]
        pkg_root = str(Path(__file__).resolve().parents[2])
        path = os.pathsep.join(p for p in (pkg_root, os.environ.get("PYTHONPATH", "")) if p)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": path}
        try:
            r = run_killable(cmd, stage.timeout_s, memory_mb=self.memory_mb, text=True, encoding="utf-8",
                             errors="replace", env=env, cwd=str(workdir))
        except subprocess.TimeoutExpired:
            return {"values": {}, "errors": [f"timeout after {stage.timeout_s}s"]}
        if out_file.exists():
            res = json.loads(out_file.read_text(encoding="utf-8"))
            res.setdefault("log", (r.stdout or "")[-4000:])
            return res
        tail = (r.stderr or r.stdout or "")[-3000:]
        return {"values": {}, "errors": [f"stage process exited {r.returncode}", tail]}


def run_ladder(task: Task, candidate_dir: Path, through: str, seed: int = 0,
               runner: Any = None, stages: Optional[Sequence[str]] = None,
               artifacts_dir: Optional[Path] = None) -> list[StageOutcome]:
    """Evaluate a candidate on the ladder through `through` (or exactly `stages`)."""
    runner = runner or SubprocessRunner()
    ladder = task.ladder(through) if stages is None else [task.stage(s) for s in stages]
    outcomes = []
    with tempfile.TemporaryDirectory(prefix="gh-eval-") as td:
        cand = Path(td) / "candidate"
        cand.mkdir()
        copy_candidate(task, candidate_dir, cand)
        for stage in ladder:
            work = Path(td) / f"stage-{stage.name}"
            work.mkdir()
            protocol, detail = protocol_for(stage, task.data)
            started, t0 = now_iso(), time.monotonic()
            res = runner.run_stage(task, stage, cand, seed, work)
            secs = time.monotonic() - t0
            detail = {**detail, **({"log": res["log"]} if res.get("log") else {})}
            outcome = StageOutcome(
                stage=stage.name, protocol=protocol, detail=detail,
                readings=readings_from(res.get("values", {}), stage.outputs),
                errors=tuple(res.get("errors", ())), seed=seed, started=started, seconds=secs)
            if artifacts_dir is not None:
                _keep_artifacts(work, Path(artifacts_dir) / stage.name)
            outcomes.append(outcome)
            if not outcome.ok:
                break
    return outcomes


def _keep_artifacts(work: Path, dest: Path) -> None:
    files = [p for p in work.rglob("*") if p.is_file() and p.name != "_stage_result.json"]
    for p in files:
        target = dest / p.relative_to(work)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
