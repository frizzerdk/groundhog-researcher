"""Learnings: what the run knows about how to do better at the task.

Every store gives the general sense as text (`str(store.get())`), one item by
key, a text search, and a write. Two hooks let a store derive its own content:
`add_attempt` runs at each commit and must be fast; `update` runs from the loop,
may call LLMs, and returns what it spent. A graph store also exposes its nodes
and edges, so a strategy can walk from an attempt to its ideas and on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

if TYPE_CHECKING:
    from groundhog.base.history import Attempt


@dataclass
class View:
    """Text ready for a prompt, plus the keys it shows."""

    text: str
    keys: Sequence[str] = ()

    def __str__(self) -> str:
        return self.text


class Learnings(ABC):
    @abstractmethod
    def get(self, key: Optional[str] = None) -> View:
        """No key: the general sense of the run. A key: that one item in full."""

    @abstractmethod
    def search(self, text: str, limit: int = 10) -> View: ...

    @abstractmethod
    def add(self, text: str, about: Optional[str] = None, cites: Sequence[str] = (), by: str = "") -> str:
        """A strategy's own learning, about an item or the run. Returns its key."""

    def add_attempt(self, attempt: "Attempt") -> None:  # noqa: B027
        """A new attempt is committed."""

    def update(self) -> float:
        """Derive what the new attempts show. Returns the cost in USD."""
        return 0.0


@dataclass
class Edge:
    kind: str
    src: str
    dst: str
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Node:
    key: str
    kind: str
    text: str
    fields: Mapping[str, Any] = field(default_factory=dict)
    graph: Optional["GraphLearnings"] = field(default=None, repr=False, compare=False)

    def edges(self, kind: Optional[str] = None) -> list[Edge]:
        return self.graph.edges(self.key, kind) if self.graph else []

    def neighbors(self, kind: Optional[str] = None) -> list["Node"]:
        out = []
        for e in self.edges(kind):
            n = self.graph.node(e.dst if e.src == self.key else e.src)
            if n is not None:
                out.append(n)
        return out


class GraphLearnings(Learnings):
    """Learnings held as a graph: attempt and idea nodes, joined by edges."""

    @abstractmethod
    def node(self, key: str) -> Optional[Node]: ...

    @abstractmethod
    def nodes(self, kind: Optional[str] = None) -> list[Node]: ...

    @abstractmethod
    def edges(self, key: Optional[str] = None, kind: Optional[str] = None) -> list[Edge]:
        """Edges touching `key` (either end), or all edges."""
