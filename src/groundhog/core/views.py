"""Derived views: scores, best, trunks, families. Nothing here is stored.

A score is read from measurements with a scorer on one measurement protocol.
By default the protocol is the stage's current one; `same_as` declarations
and `parts` decide what else counts as comparable. No score is not zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

from groundhog.base.history import Attempt, AttemptHistory
from groundhog.base.measurement import PROTOCOL_PARTS, Measurement, MeasurementStore, Protocol
from groundhog.base.task import Score, Scorer, Task
from groundhog.core.fingerprint import protocol_for

NO_CHANGE = "no-change"


@dataclass(frozen=True)
class ScoreStat:
    attempt: str
    score: Score
    n: int
    spread: float
    measurements: Sequence[str]


def _mean(scores: Sequence[Score]) -> Score:
    if isinstance(scores[0], tuple):
        return tuple(sum(s[i] for s in scores) / len(scores) for i in range(len(scores[0])))
    return sum(scores) / len(scores)


def _spread(scores: Sequence[Score]) -> float:
    if len(scores) < 2:
        return 0.0
    xs = [s[0] if isinstance(s, tuple) else s for s in scores]
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


class _Classes:
    """Union-find over (part, fingerprint) from same_as declarations."""

    def __init__(self, decls: Iterable):
        self.parent: dict = {}
        for d in decls:
            self.union((d.part, d.a), (d.part, d.b))

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)

    def key(self, p: Protocol, parts: Sequence[str]) -> tuple:
        return tuple(self.find((part, getattr(p, part))) for part in parts)


class Views:
    def __init__(self, task: Task, history: AttemptHistory, store: MeasurementStore,
                 include_sealed: bool = False, parts: Sequence[str] = PROTOCOL_PARTS):
        self.task = task
        self.history = history
        self.store = store
        self.include_sealed = include_sealed
        self.parts = parts

    def current_protocol(self, stage: str) -> Protocol:
        return protocol_for(self.task.stage(stage), self.task.data)[0]

    def comparable(self, stage: str, protocol: Optional[Protocol] = None) -> list[Measurement]:
        """Measurements at `stage` comparable with `protocol` (default: the current one)."""
        protocol = protocol or self.current_protocol(stage)
        classes = _Classes(self.store.same_as())
        want = classes.key(protocol, self.parts)
        return [m for m in self.store.for_stage(stage, self.include_sealed)
                if classes.key(m.protocol, self.parts) == want]

    def scores(self, stage: str, scorer: Optional[Scorer] = None,
               protocol: Optional[Protocol] = None) -> dict[str, ScoreStat]:
        scorer = scorer or self.task.stage(stage).scorer
        if scorer is None:
            raise ValueError(f"stage {stage!r} has no default scorer; pass one")
        by_attempt: dict[str, list[tuple[Score, str]]] = {}
        for m in self.comparable(stage, protocol):
            if not m.ok:
                continue
            s = scorer(m.values())
            if s is None:
                continue
            by_attempt.setdefault(m.attempt, []).append((s, m.id))
        return {a: ScoreStat(a, _mean([s for s, _ in v]), len(v), _spread([s for s, _ in v]),
                             [i for _, i in v])
                for a, v in by_attempt.items()}

    def can_lead(self, a: Attempt) -> bool:
        return a.ok and NO_CHANGE not in a.flags

    def ranking(self, stage: str, scorer: Optional[Scorer] = None,
                protocol: Optional[Protocol] = None) -> list[tuple[Attempt, ScoreStat]]:
        scores = self.scores(stage, scorer, protocol)
        rows = [(a, scores[a.id]) for a in self.history if a.id in scores and self.can_lead(a)]
        rows.sort(key=lambda r: r[1].score, reverse=True)
        return rows

    def best(self, stage: str, scorer: Optional[Scorer] = None,
             protocol: Optional[Protocol] = None) -> Optional[tuple[Attempt, ScoreStat]]:
        r = self.ranking(stage, scorer, protocol)
        return r[0] if r else None

    def trunks(self, stage: str, scorer: Optional[Scorer] = None, margin: float = 0.0) -> list[list[Attempt]]:
        """Chains where each step improved on its parent. Unscored steps are not judged."""
        scores = self.scores(stage, scorer)
        attempts = {a.id: a for a in self.history}

        def improves(a: Attempt) -> bool:
            if not a.parent or a.parent not in scores or a.id not in scores or not self.can_lead(a):
                return False
            child, parent = scores[a.id].score, scores[a.parent].score
            if isinstance(child, tuple):
                return child > parent
            return child > parent + margin

        improved = {aid for aid, a in attempts.items() if improves(a)}
        heads = [a for a in attempts.values()
                 if a.id in improved and not any(c.parent == a.id and c.id in improved
                                                 for c in attempts.values())]
        chains = []
        for head in heads:
            chain = [head]
            cur = head
            while cur.id in improved:
                cur = attempts[cur.parent]
                chain.append(cur)
            chains.append(list(reversed(chain)))
        chains.sort(key=lambda c: scores[c[-1].id].score, reverse=True)
        return chains

    def family_root(self, a: Attempt) -> Attempt:
        """The attempt that founded `a`'s core direction."""
        cur = a
        while cur.parent:
            parent = self.history.get(cur.parent)
            if parent.core_direction.strip() != cur.core_direction.strip():
                break
            cur = parent
        return cur

    def families(self) -> dict[str, list[Attempt]]:
        out: dict[str, list[Attempt]] = {}
        for a in self.history:
            out.setdefault(self.family_root(a).id, []).append(a)
        return out


def score_text(s: Optional[Score], fmt: Callable[[float], str] = lambda x: f"{x:.4g}") -> str:
    if s is None:
        return "-"
    if isinstance(s, tuple):
        return "(" + ", ".join(fmt(x) for x in s) + ")"
    return fmt(s)
