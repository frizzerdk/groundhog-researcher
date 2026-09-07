"""Search — the policy that decides what the optimizer does next.

The optimizer loop is "ask the search, run the plan, repeat". A Search
reads the toolkit (history, learnings, the population view, the rng)
and answers ONE question per iteration: which strategy runs next, with
what config, on which prior. It never runs anything and never writes
to the store — those stay with the strategy and the optimizer.

A Plan is that answer. ``strategy`` names a registered strategy (or is
the instance itself, for a search that owns its operators — the default
rotation does). ``config`` is a call-time override in the strategy's own
vocabulary. ``prior`` names the attempt the strategy should build on;
``None`` leaves selection to the strategy (which normally asks
``toolkit.get_prior``). The optimizer honors ``prior`` by pinning
``toolkit.get_prior`` to it for the duration of the call, so every
existing strategy obeys the plan without knowing a Search exists.

``next`` returning ``None`` means the search has nothing more to do and
the run ends early — a budget or a convergence criterion lives here,
not in the loop.

Searches are consumers of derived views: decision-relevant state should
be re-derivable from the attempt tree (``toolkit.population()``) rather
than accumulated on the search object, so a resumed run and a fresh
process decide the same way. In-memory caches are fine; facts are not.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

from groundhog.base.strategy import Strategy


@dataclass(frozen=True)
class Plan:
    """One decision: run ``strategy`` with ``config`` on ``prior``.

    ``reason`` is a one-line human explanation the optimizer logs.
    """
    strategy: Union[str, Strategy]
    config: Optional[Dict[str, Any]] = None
    prior: Optional[str] = None
    reason: str = ""


class Search(ABC):
    """Interface for a search policy."""

    @abstractmethod
    def next(self, toolkit) -> Optional[Plan]:
        """Decide the next plan, or ``None`` to end the run."""
        ...
