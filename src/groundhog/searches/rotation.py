"""RotationSearch — the weighted schedule, with its cursor persisted in the run dir.

``[(Improve(), 14), (CrossPollinate(), 5), (FreshApproach(), 1)]`` expands
to a 20-slot schedule the search cycles through. Plans never name a prior:
each strategy keeps its own selection (``toolkit.get_prior``), exactly as
before the Search seam existed.

Store-derive rule: the schedule position matters (a chunked campaign of
``groundhog run -n 1`` calls must continue the rotation, not restart it at
slot 0), so it is STORED — ``rotation_state.json`` beside ``queue.json``,
advanced under the shared file lock and written atomically. The position
is kept modulo the schedule length; deleting the file (or changing the
schedule) restarts the rotation at the schedule start. A one-slot schedule
has no rotation to continue and a toolkit without a run path has nowhere
to persist — both fall back to an in-memory cycle.
"""

import json
from itertools import cycle
from pathlib import Path
from typing import Optional, Sequence

from groundhog.base.search import Plan, Search
from groundhog.base.strategy import Strategy


class RotationSearch(Search):
    STATE_FILENAME = "rotation_state.json"

    def __init__(self, schedule: Sequence[Strategy]):
        if not schedule:
            raise ValueError("RotationSearch needs at least one strategy")
        self.schedule = list(schedule)
        self._cycle = cycle(self.schedule)

    def next(self, toolkit) -> Optional[Plan]:
        return Plan(strategy=self._advance(toolkit))

    def _advance(self, toolkit) -> Strategy:
        path = getattr(toolkit, "path", None)
        if len(self.schedule) < 2 or path is None:
            return next(self._cycle)
        from groundhog.utils.fileio import atomic_write_text, locked
        state_path = Path(path) / self.STATE_FILENAME
        with locked(state_path):
            try:
                pos = int(json.loads(
                    state_path.read_text(encoding="utf-8"))["position"])
            except (OSError, ValueError, KeyError, TypeError):
                pos = 0
            strategy = self.schedule[pos % len(self.schedule)]
            atomic_write_text(state_path, json.dumps(
                {"position": (pos + 1) % len(self.schedule)}))
        return strategy
