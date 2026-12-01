"""Task = Data + Context + Evaluation function.

The evaluation function is a ladder of stages, cheap to expensive. Each stage
reads one named data split, gives labeled and typed readings (never a score),
and carries a default scorer that is applied read-side. A stage without its
own scorer scores pass = 1.0; a failed measurement gets no score and ranks
below every scored one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

Score = Union[float, tuple]
Scorer = Callable[[Mapping[str, Any]], Optional[Score]]


def passed(readings: Mapping[str, Any]) -> Score:
    return 1.0


@dataclass(frozen=True)
class Output:
    """Declares one reading a stage gives: what it is, its unit, what it counts."""

    label: str
    unit: str = ""
    type: str = "number"


@dataclass(frozen=True)
class Split:
    """One named data split. A test split only measures, it never steers."""

    name: str
    paths: Sequence[Path] = ()
    test: bool = False
    description: str = ""


@dataclass
class Data:
    """Every input that introduces variance into evaluation."""

    splits: Sequence[Split] = ()
    root: Optional[Path] = None

    def split(self, name: str) -> Split:
        for s in self.splits:
            if s.name == name:
                return s
        raise KeyError(f"no data split {name!r}")

    def is_test(self, name: Optional[str]) -> bool:
        if name is None:
            return False
        return any(s.name == name and s.test for s in self.splits)


@dataclass
class StageContext:
    """What a stage function receives besides the candidate directory."""

    stage: "Stage"
    data: Data
    seed: int
    workdir: Path
    settings: Mapping[str, Any]

    def split_paths(self) -> Sequence[Path]:
        if self.stage.split is None:
            return ()
        return self.data.split(self.stage.split).paths


StageFn = Callable[[Path, StageContext], Mapping[str, Any]]


class StageFailed(Exception):
    """Raised by a stage function to stop the ladder, with optional partial readings."""

    def __init__(self, reason: str, readings: Optional[Mapping[str, Any]] = None):
        super().__init__(reason)
        self.reason = reason
        self.readings = dict(readings or {})


@dataclass
class Stage:
    """One rung of the evaluation ladder."""

    name: str
    fn: StageFn
    split: Optional[str] = None
    scorer: Scorer = passed
    outputs: Mapping[str, Output] = field(default_factory=dict)
    settings: Mapping[str, Any] = field(default_factory=dict)
    helpers: Sequence[Path] = ()
    libs: Sequence[str] = ()
    timeout_s: Optional[float] = None
    description: str = ""


@dataclass
class Task:
    """The problem definition.

    `candidate` lists the files (globs, relative to the workspace) that make up
    a candidate. Everything else an attempt writes is an artifact.
    """

    name: str
    stages: Sequence[Stage]
    candidate: Sequence[str]
    context: str = ""
    data: Data = field(default_factory=Data)
    seed_files: Mapping[str, str] = field(default_factory=dict)
    ignore: Sequence[str] = ()
    source: Optional[Path] = None

    def stage(self, name: str) -> Stage:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"no stage {name!r}; stages are {[s.name for s in self.stages]}")

    def stage_index(self, name: str) -> int:
        return [s.name for s in self.stages].index(self.stage(name).name)

    def ladder(self, through: str) -> Sequence[Stage]:
        return list(self.stages)[: self.stage_index(through) + 1]

    def is_test_stage(self, name: str) -> bool:
        return self.data.is_test(self.stage(name).split)
