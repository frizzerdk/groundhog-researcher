"""Prior selection: which committed attempt to build on next. A policy, not a rule."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from groundhog.base.history import Attempt
from groundhog.core.views import Views


@dataclass
class RankWeighted:
    """Pick by rank: weight 1/(rank+1)**power; with probability `explore`, pick any leader."""

    power: float = 1.0
    explore: float = 0.15
    top_k: Optional[int] = None

    def pick(self, views: Views, stage: str, rng: random.Random) -> Optional[Attempt]:
        ranked = [a for a, _ in views.ranking(stage)]
        if not ranked:
            leaders = [a for a in views.history if views.can_lead(a)]
            return rng.choice(leaders) if leaders else None
        if self.top_k:
            ranked = ranked[: self.top_k]
        if rng.random() < self.explore:
            return rng.choice(ranked)
        weights = [1.0 / (i + 1) ** self.power for i in range(len(ranked))]
        return rng.choices(ranked, weights=weights, k=1)[0]
