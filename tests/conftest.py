"""Shared fixtures: a tiny three-stage task written to disk, and helpers to make attempts.

The task's candidate is `solution.py`, a plain Python file the stages `exec`:
    VALUE = 0.5          the reading the val/test stages report
    FAIL_VAL = True      val raises StageFailed with a partial reading
    SLEEP = 3            smoke sleeps (for runner timeouts)
Ladder: smoke (split train) -> val (split val) -> test (split test, sealed).
"""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path
from typing import Optional

import pytest

from groundhog.core.evaluate import InProcessRunner
from groundhog.core.run import CORE_DIRECTION, Run

TASK_SOURCE = '''\
import time
from pathlib import Path

from groundhog.base.task import Data, Output, Split, Stage, StageFailed, Task

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def _solution(candidate):
    ns = {}
    exec((candidate / "solution.py").read_text(encoding="utf-8"), ns)
    return ns


def _files(candidate):
    return ",".join(sorted(p.relative_to(candidate).as_posix()
                           for p in candidate.rglob("*") if p.is_file()))


def smoke(candidate, ctx):
    ns = _solution(candidate)
    time.sleep(float(ns.get("SLEEP", 0)))
    return {"runs": True, "files": _files(candidate)}


def val(candidate, ctx):
    ns = _solution(candidate)
    if ns.get("FAIL_VAL"):
        raise StageFailed("val refused", {"partial": 1.0})
    n = len(ctx.split_paths()[0].read_text(encoding="utf-8").split())
    return {"value": float(ns["VALUE"]), "n": n}


def test(candidate, ctx):
    ns = _solution(candidate)
    return {"value": float(ns["VALUE"]) - 0.01}


task = Task(
    name="tiny",
    context="Make VALUE large.",
    candidate=["solution.py"],
    data=Data(splits=[
        Split("train", [DATA / "train.txt"]),
        Split("val", [DATA / "val.txt"]),
        Split("test", [DATA / "test.txt"], test=True),
    ], root=DATA),
    stages=[
        Stage("smoke", smoke, split="train", scorer=lambda r: 0.0 if r.get("runs") else None),
        Stage("val", val, split="val", outputs={"value": Output("value", "points")},
              scorer=lambda r: r.get("value")),
        Stage("test", test, split="test", scorer=lambda r: r.get("value")),
    ],
    seed_files={"solution.py": "VALUE = 0.1\\n"},
    source=Path(__file__),
)
'''


def write_task(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    data = root / "data"
    data.mkdir(exist_ok=True)
    (data / "train.txt").write_text("1 2 3\n", encoding="utf-8")
    (data / "val.txt").write_text("1 2 3 4\n", encoding="utf-8")
    (data / "test.txt").write_text("9 9\n", encoding="utf-8")
    path = root / "task.py"
    path.write_text(TASK_SOURCE, encoding="utf-8")
    return path


def load_module(path: Path, name: Optional[str] = None):
    name = name or f"gh_test_mod_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def task_file(tmp_path) -> Path:
    return write_task(tmp_path / "taskdir")


@pytest.fixture
def task(task_file):
    mod = load_module(task_file)
    yield mod.task
    sys.modules.pop(mod.__name__, None)


@pytest.fixture
def run(tmp_path, task) -> Run:
    """In-process runner: fast, used by most tests."""
    return Run(task, tmp_path / "run", working_stage="val", runner=InProcessRunner())


@pytest.fixture
def subprocess_run(tmp_path, task) -> Run:
    """The default SubprocessRunner, loading the task via task.source."""
    return Run(task, tmp_path / "run", working_stage="val")


def make_attempt(run: Run, value: float = 0.5, parent: Optional[str] = None,
                 direction: Optional[str] = "use a constant", producer: str = "test",
                 extra: str = "", declare: Optional[str] = None, measure: Optional[bool] = None):
    """Start, write solution.py (+ core_direction.md), commit."""
    ws = run.start(parent=parent, producer=producer)
    (ws.path / "solution.py").write_text(f"VALUE = {value}\n{extra}", encoding="utf-8", newline="\n")
    if declare:
        ws.declare_new_direction(declare)
    if direction is not None:
        (ws.path / CORE_DIRECTION).write_text(direction + "\n", encoding="utf-8")
    return ws.commit(measure=measure)
