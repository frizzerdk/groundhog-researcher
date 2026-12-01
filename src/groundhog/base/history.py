"""Attempt history: an immutable tree of attempts.

An attempt records how one candidate was made. Its measurements are not part
of it. A workspace is the private directory one attempt lives in between start
and commit or abort.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

DONE = "done"
FAILED = "failed"


@dataclass(frozen=True)
class Attempt:
    id: str
    seq: int
    parent: Optional[str]
    name: str
    status: str
    producer: str
    created: str
    core_direction: str = ""
    failure: str = ""
    flags: Sequence[str] = ()
    cost_usd: float = 0.0
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == DONE

    @property
    def short(self) -> str:
        return f"#{self.seq}"


@dataclass
class Commit:
    """What a finished workspace hands to the history."""

    name: str
    status: str
    producer: str
    core_direction: str = ""
    failure: str = ""
    flags: Sequence[str] = ()
    cost_usd: float = 0.0
    meta: Mapping[str, Any] = field(default_factory=dict)


class AttemptHistory(ABC):
    """The record. Implementations decide the on-disk shape."""

    @abstractmethod
    def open_workspace(self, parent: Optional[str], label: str) -> Path:
        """Make a fresh directory holding the parent's files (empty for no parent)."""

    @abstractmethod
    def commit(self, workspace: Path, parent: Optional[str], commit: Commit,
               files: Sequence[Path]) -> Attempt:
        """Record the listed workspace files as one attempt, atomically."""

    @abstractmethod
    def discard_workspace(self, workspace: Path) -> None: ...

    @abstractmethod
    def get(self, ref: str) -> Attempt:
        """Look up by id, unique id prefix, or `#seq`."""

    @abstractmethod
    def __iter__(self) -> Iterator[Attempt]: ...

    @abstractmethod
    def files(self, attempt: str) -> Sequence[str]: ...

    @abstractmethod
    def read(self, attempt: str, path: str) -> bytes: ...

    @abstractmethod
    def materialize(self, attempt: str, dest: Path, include_record: bool = False) -> Path:
        """Write the attempt's files into `dest` (read-only use)."""

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def children(self, attempt: str) -> list[Attempt]:
        return [a for a in self if a.parent == attempt]

    def lineage(self, attempt: str) -> list[Attempt]:
        out = []
        cur: Optional[str] = attempt
        while cur:
            a = self.get(cur)
            out.append(a)
            cur = a.parent
        return out
