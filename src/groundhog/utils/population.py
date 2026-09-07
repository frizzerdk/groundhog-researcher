"""Population — the read-side view a search consumes, built once per change.

A search algorithm reasons about the attempt tree as a whole: scores,
lineage, which children failed to improve on their parent, which family
each node belongs to, how far the run is past its last improvement. The
store answers each of those with a file read per attempt, so a decision
that asks for all of them re-reads the run for every choice. A
``Population`` reads the run ONCE into plain ``Node`` records and
answers every question from memory; ``PopulationView`` (``toolkit
.population()``) rebuilds it only when the committed set changes.

Everything here is derived: nothing is persisted, scores come from the
scorer at build time (the "raw results, never scores" rule holds — a
different scorer builds a different population), and deleting the view
loses nothing.

Behavioral signature CONVENTION (not core schema)
------------------------------------------------
``Node.signature`` is a tuple of floats an evaluator recorded so
candidates can be compared by *how* they behave rather than by one
number (FunSearch-style clustering). Sources, in order: a last-stage
metric ``signature`` holding a list of numbers; otherwise the per-cell
table convention shared with ``utils.queries`` (a dict metric under
``cells`` or a ``*_by_cell`` key, values in sorted-key order). Absent
both, ``None``.
"""

import threading
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Tuple

from groundhog.base.attempt_history import Attempt, AttemptHistory
from groundhog.base.types import StageResult

Scorer = Callable[[StageResult], float]


@dataclass(frozen=True)
class Node:
    """One committed attempt, reduced to the facts a search decides on.

    ``score`` is ``None`` when the attempt cannot be scored (failed, no
    recorded result, scorer raised). ``family`` is the normalized core
    direction (``None`` for the no-direction sentinel family).
    ``children`` are ids in history order; ``depth`` counts parents
    present in the population (a root, or an orphan, is 0).
    """
    id: str
    parent: Optional[str]
    created_at: float
    status: str
    score: Optional[float]
    family: Optional[str]
    strategy: Optional[str]
    cost: float
    non_promotable: bool
    signature: Optional[Tuple[float, ...]]
    children: Tuple[str, ...]
    depth: int

    @property
    def done(self) -> bool:
        return self.status == "done"

    @property
    def scored(self) -> bool:
        return self.score is not None


class Population:
    """Immutable snapshot of the committed attempts, in history order."""

    def __init__(self, nodes: List[Node], attempts: Dict[str, Attempt],
                 fingerprint=None):
        self._order = [n.id for n in nodes]
        self._nodes = {n.id: n for n in nodes}
        self._attempts = attempts
        self.fingerprint = fingerprint

    @classmethod
    def build(cls, history: AttemptHistory, scorer: Optional[Scorer] = None,
              fingerprint=None) -> "Population":
        """Read every committed attempt (done and failed) once.

        Open workspaces are never nodes — only committed attempts are
        facts of the run. Order is the backend's own ``list`` order, so
        derived views agree with ``derive_trunks``/``derive_families``.
        """
        from groundhog.utils.direction import (
            normalize_direction, read_direction_from_attempt,
        )
        attempts = [a for a in history.list(only_done=False)
                    if a.status in ("done", "fail")]
        children: Dict[str, List[str]] = {}
        for a in attempts:
            if a.parent is not None:
                children.setdefault(a.parent, []).append(a.id)

        raw = []
        for a in attempts:
            result = _result_of(a)
            metadata = _metadata_of(a)
            text = read_direction_from_attempt(a)
            raw.append({
                "id": a.id,
                "parent": a.parent,
                "created_at": a.created_at,
                "status": a.status,
                "score": _score_of(result, scorer),
                "family": normalize_direction(text) if text else None,
                "strategy": metadata.get("strategy"),
                "cost": _as_float(metadata.get("cost")) or 0.0,
                "non_promotable": bool(metadata.get("non_promotable", False)),
                "signature": _signature_of(result),
                "children": tuple(children.get(a.id, ())),
            })

        present = {r["id"] for r in raw}
        depths: Dict[str, int] = {}

        def depth_of(rid, parent_of):
            chain = []
            cur = rid
            while cur is not None and cur not in depths:
                chain.append(cur)
                p = parent_of.get(cur)
                cur = p if (p is not None and p in present) else None
            base = depths.get(cur, -1) if cur is not None else -1
            for node_id in reversed(chain):
                base += 1
                depths[node_id] = base
            return depths[rid]

        parent_of = {r["id"]: r["parent"] for r in raw}
        nodes = [Node(depth=depth_of(r["id"], parent_of), **r) for r in raw]
        return cls(nodes, {a.id: a for a in attempts}, fingerprint=fingerprint)

    # --- access -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self._order)

    def __iter__(self) -> Iterator[Node]:
        return (self._nodes[i] for i in self._order)

    def __contains__(self, node_id) -> bool:
        return node_id in self._nodes

    def __getitem__(self, node_id: str) -> Node:
        return self._nodes[node_id]

    def get(self, node_id: str) -> Optional[Node]:
        return self._nodes.get(node_id)

    @property
    def nodes(self) -> List[Node]:
        return list(self)

    def attempt(self, node_id: str) -> Attempt:
        """The backing Attempt for a node — the object strategies consume."""
        return self._attempts[node_id]

    # --- tree -------------------------------------------------------------

    @property
    def roots(self) -> List[Node]:
        return [n for n in self if n.parent is None]

    def children_of(self, node_id: str) -> List[Node]:
        return [self._nodes[c] for c in self._nodes[node_id].children]

    def parent_of(self, node_id: str) -> Optional[Node]:
        p = self._nodes[node_id].parent
        return self._nodes.get(p) if p is not None else None

    def lineage(self, node_id: str) -> List[Node]:
        """Root-to-node chain within the population (stops at a missing parent)."""
        chain = []
        cur = self._nodes.get(node_id)
        while cur is not None:
            chain.append(cur)
            cur = self.parent_of(cur.id)
        chain.reverse()
        return chain

    def improvements(self, node_id: str) -> int:
        """Children that beat their parent under the build scorer."""
        parent = self._nodes[node_id]
        return sum(1 for c in self.children_of(node_id) if _improved(parent, c))

    def failed_children(self, node_id: str) -> int:
        """Children that did NOT beat their parent — failed, unscored, or
        no better. REx's per-node refinement-failure count."""
        return len(self._nodes[node_id].children) - self.improvements(node_id)

    # --- scores -----------------------------------------------------------

    def scored(self) -> List[Node]:
        """Done attempts with a score, in history order."""
        return [n for n in self if n.done and n.scored]

    @property
    def best(self) -> Optional[Node]:
        """Highest-scoring done attempt; the earliest on a tie."""
        best = None
        for n in self.scored():
            if best is None or n.score > best.score:
                best = n
        return best

    def trajectory(self) -> List[float]:
        """Best-so-far after each scored attempt, in history order."""
        out, best = [], None
        for n in self.scored():
            best = n.score if best is None else max(best, n.score)
            out.append(best)
        return out

    @property
    def since_improvement(self) -> int:
        """Scored attempts committed after the one that set the current best."""
        scored = self.scored()
        best_index = -1
        best = None
        for i, n in enumerate(scored):
            if best is None or n.score > best:
                best, best_index = n.score, i
        return len(scored) - best_index - 1 if best_index >= 0 else 0

    # --- families / trunks / signatures -----------------------------------

    def families(self, *, only_done: bool = True) -> List[List[Node]]:
        """Nodes grouped by family key; the same grouping and order as
        ``AttemptHistory.derive_families`` (members by creation, families
        by oldest member)."""
        groups: Dict[Optional[str], List[Node]] = {}
        for n in self:
            if only_done and not n.done:
                continue
            groups.setdefault(n.family, []).append(n)
        for members in groups.values():
            members.sort(key=lambda x: (x.created_at, x.id))
        return sorted(groups.values(), key=lambda g: (g[0].created_at, g[0].id))

    def family_sizes(self, *, only_done: bool = True) -> Dict[Optional[str], int]:
        return {g[0].family: len(g) for g in self.families(only_done=only_done)}

    def family_members(self, family: Optional[str], *, only_done: bool = True) -> List[Node]:
        return [n for n in self if n.family == family and (n.done or not only_done)]

    def trunks(self) -> List[List[Node]]:
        """Improvement chains over done attempts — the same algorithm as
        ``AttemptHistory.derive_trunks``: from each root, step to the first
        child that strictly out-scores the current best, until none does.
        Unscoreable nodes count as -1."""
        done = [n for n in self if n.done]
        done_ids = {n.id for n in done}
        trunks = []
        for root in done:
            if root.parent is not None:
                continue
            trunk = [root]
            current = root
            current_score = _score_or_neg(current)
            while True:
                best_child, best_score = None, current_score
                for cid in current.children:
                    if cid not in done_ids:
                        continue
                    child = self._nodes[cid]
                    s = _score_or_neg(child)
                    if s > best_score:
                        best_child, best_score = child, s
                if best_child is None:
                    break
                trunk.append(best_child)
                current, current_score = best_child, best_score
            trunks.append(trunk)
        return trunks

    def leaders(self) -> List[Node]:
        """The tip of every trunk."""
        return [t[-1] for t in self.trunks()]

    def by_signature(self) -> Dict[Tuple[float, ...], List[Node]]:
        """Done attempts grouped by identical behavioral signature."""
        groups: Dict[Tuple[float, ...], List[Node]] = {}
        for n in self:
            if n.done and n.signature is not None:
                groups.setdefault(n.signature, []).append(n)
        return groups


class PopulationView:
    """``toolkit.population()`` — a cached Population for the toolkit's history.

    Rebuilt only when ``history.fingerprint()`` changes (a new commit, a
    synced-in attempt). Keyed by the scorer: the default is the task's
    live scorer through ``toolkit.through``; pass ``scorer=`` for another
    reading of the same tree. Safe to share across the optimizer's worker
    views — one build serves every concurrent decision.
    """

    def __init__(self, toolkit):
        self._toolkit = toolkit
        self._lock = threading.Lock()
        self._cache: Dict[object, tuple] = {}
        self.builds = 0

    def __call__(self, scorer: Optional[Scorer] = None) -> Population:
        tk = self._toolkit
        if scorer is None:
            from groundhog.utils.selection import scorer_for
            through = getattr(tk, "through", None)
            key = ("through", through)
            scorer = scorer_for(tk.task, through)
        else:
            key = ("scorer", id(scorer))
        history = tk.history
        fingerprint = history_fingerprint(history)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None and hit[0] == fingerprint:
                return hit[2]
            population = Population.build(history, scorer, fingerprint=fingerprint)
            self.builds += 1
            # The scorer is kept alive alongside its id so the key cannot be
            # recycled by a new object at the same address.
            self._cache[key] = (fingerprint, scorer, population)
            return population

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()


def history_fingerprint(history: AttemptHistory):
    """A token that changes whenever the committed set changes.

    Backends may expose a cheap ``fingerprint()``; the fallback derives it
    from ``list()`` (ids plus status — a folder workspace keeps its id
    when its commit renames it done).
    """
    fn = getattr(history, "fingerprint", None)
    if callable(fn):
        return fn()
    return tuple((a.id, a.status) for a in history.list(only_done=False))


# --- per-attempt readers (tolerant: a bad record is a None, never a crash) --

def _result_of(attempt):
    try:
        result = attempt.result
    except Exception:
        return None
    return result if result.stages else None


def _metadata_of(attempt) -> dict:
    try:
        return attempt.metadata or {}
    except Exception:
        return {}


def _score_of(result, scorer: Optional[Scorer]) -> Optional[float]:
    if result is None or scorer is None or not result.completed:
        return None
    try:
        return float(scorer(list(result.stages.values())[-1]))
    except Exception:
        return None


def _signature_of(result) -> Optional[Tuple[float, ...]]:
    if result is None:
        return None
    metrics = list(result.stages.values())[-1].metrics or {}
    explicit = metrics.get("signature")
    if isinstance(explicit, (list, tuple)):
        return _as_vector(explicit)
    for key in sorted(metrics):
        value = metrics[key]
        if isinstance(value, dict) and (key == "cells" or key.endswith("_by_cell")):
            return _as_vector([value[k] for k in sorted(value)])
    return None


def _as_vector(values) -> Optional[Tuple[float, ...]]:
    try:
        return tuple(float(v) for v in values)
    except (TypeError, ValueError):
        return None


def _as_float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _score_or_neg(node: Node) -> float:
    return node.score if node.score is not None else -1.0


def _improved(parent: Node, child: Node) -> bool:
    if child.score is None or not child.done:
        return False
    return parent.score is None or child.score > parent.score
