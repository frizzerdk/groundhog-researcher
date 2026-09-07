"""Prior selection — potential-weighted random across trunk leaders.

Vault: Strategy — Selection.md, Selection_PotentialScore.md

Selects which attempt to build from next. High-scoring trunks get picked more,
but short/unexplored trunks get an exploration bonus. Long, well-explored
trunks get deprioritized.

Every fact the formula needs (trunks, scores, family sizes, the
non-promotable flag) comes from a ``Population`` — the cached read-side
view — so a decision costs one dict walk, not a re-read of the run.
"""

import math
import random as rand_module
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Callable, List, Optional

from groundhog.base.attempt_history import Attempt, AttemptHistory
from groundhog.base.types import StageResult
from groundhog.utils.population import Population


@dataclass(frozen=True)
class SelectionPolicy:
    """Prior-selection tuning as plain data.

    Lives on the toolkit (``toolkit.selection``); the default ``get_prior``
    installed by ``assemble_toolkit`` reads it on every call. Consumers tune
    selection by replacing this object — never by rewriting ``get_prior``.
    """
    trunk_weight: float = 0.3
    direction_weight: float = 0.5
    direction_decay: float = 0.1
    exclude_non_promotable: bool = True

    def kwargs(self) -> dict:
        return asdict(self)


def scorer_for(task, through: Optional[str] = None) -> Callable[[StageResult], float]:
    """The task's live stage scorer: score fn of the last stage through ``through``.

    Shared by the optimizer and the toolkit's default prior selector so there
    is exactly one way a raw StageResult becomes a comparable score.
    """
    stages = task.evaluator.eval_stages(task.data, through=through)
    return stages[-1].score


def default_prior_selector(toolkit) -> Optional[Attempt]:
    """Default ``toolkit.get_prior``: potential-weighted selection driven by
    ``toolkit.selection`` (a SelectionPolicy). Installed by assemble_toolkit.
    Reads the cached ``toolkit.population()`` when the bench has one."""
    policy = getattr(toolkit, "selection", None) or SelectionPolicy()
    scorer = scorer_for(toolkit.task, getattr(toolkit, "through", None))
    view = getattr(toolkit, "population", None)
    population = view() if callable(view) else None
    return select_prior(toolkit.history, scorer, toolkit.rng,
                        population=population, **policy.kwargs())


@contextmanager
def pinned_prior(toolkit, prior: Optional[Attempt]):
    """Make ``toolkit.get_prior`` answer ``prior`` for the duration of the block.

    How a Search plan's ``prior`` reaches a strategy without the strategy
    knowing: strategies keep asking ``toolkit.get_prior`` and get the
    planned attempt. ``object.__setattr__`` skips Toolkit's override print
    — a scoped swap restored on exit, not a configuration change. A
    ``prior`` of ``None`` pins nothing.
    """
    if prior is None:
        yield
        return
    had = hasattr(toolkit, "get_prior")
    original = getattr(toolkit, "get_prior", None)
    object.__setattr__(toolkit, "get_prior", lambda tk: prior)
    try:
        yield
    finally:
        if had:
            object.__setattr__(toolkit, "get_prior", original)
        else:
            delattr(toolkit, "get_prior")


def select_prior(
    history: AttemptHistory,
    scorer: Callable[[StageResult], float],
    rng: rand_module.Random = None,
    *,
    trunk_weight: float = 0.3,
    direction_weight: float = 0.5,
    direction_decay: float = 0.1,
    exclude_non_promotable: bool = True,
    direction_bonus: Optional[float] = None,
    skip_non_promotable: Optional[bool] = None,
    population: Optional[Population] = None,
) -> Optional[Attempt]:
    """Select a prior using potential-weighted random across trunk leaders.

    Returns the best attempt from a probabilistically chosen trunk.
    High-scoring trunks are favored; short trunks get an unexplored bonus;
    rarer direction families get an additional bonus so successful families
    don't crowd out exploration.

    Args:
        history: attempt history to sample from.
        scorer: per-stage scorer; the last stage's score drives the score
            component.
        rng: random source. Defaults to a fresh instance.
        trunk_weight: weight on the per-trunk unexplored bonus.
        direction_weight: weight on the per-direction-family unexplored
            bonus. The "no-direction" sentinel family is skipped from this
            bonus so legacy/un-attributed attempts don't dominate.
        direction_decay: exponential decay applied as a direction family grows.
        exclude_non_promotable: skip attempts whose ``result.json``
            metadata sets ``non_promotable=True`` (e.g. duplicate
            solutions flagged by Phase 5).
        direction_bonus: compatibility alias for ``direction_weight``.
        skip_non_promotable: compatibility alias for ``exclude_non_promotable``.
        population: a prebuilt view of ``history`` under ``scorer`` (the
            toolkit's cache); built fresh when omitted.

    Formula:
        potential = score_norm
                  + trunk_weight     * exp(-0.1 * (trunk_len - 1))
                  + direction_weight * exp(-direction_decay * (family_size - 1))
    """
    if direction_bonus is not None:
        direction_weight = direction_bonus
    if skip_non_promotable is not None:
        exclude_non_promotable = skip_non_promotable

    if population is None:
        population = Population.build(history, scorer)
    trunks = population.trunks()
    if not trunks:
        return None

    rng = rng or rand_module.Random()
    # Pick each trunk's "effective leader": the highest-scoring attempt that
    # passes the filters (positive score, not non-promotable). This lets a
    # trunk whose tip is flagged still contribute its best earlier attempt
    # rather than getting dropped entirely.
    leaders = []
    for trunk in trunks:
        candidate = None
        candidate_score = -1.0
        for node in trunk:
            s = node.score if node.score is not None else -1.0
            if s <= 0:
                continue
            if exclude_non_promotable and node.non_promotable:
                continue
            if s > candidate_score:
                candidate = node
                candidate_score = s
        if candidate is not None:
            leaders.append((candidate, len(trunk)))
    if not leaders:
        return None

    global_best = max(node.score for node, _ in leaders)
    family_sizes = population.family_sizes()

    potentials = []
    for node, trunk_len in leaders:
        score_component = max(node.score / global_best, 0.01) if global_best > 0 else 0.01
        unexplored_trunk = math.exp(-0.1 * (trunk_len - 1))

        # Direction-family bonus. Sentinel ("no direction") is skipped so
        # legacy attempts don't get rewarded for being un-classified.
        if node.family is None:
            unexplored_family = 0.0
        else:
            family_size = family_sizes.get(node.family, 1)
            unexplored_family = math.exp(-direction_decay * (family_size - 1))

        potential = (
            score_component
            + trunk_weight * unexplored_trunk
            + direction_weight * unexplored_family
        )
        potentials.append(max(potential ** 2, 0.001))

    selected = rng.choices([node for node, _ in leaders], weights=potentials, k=1)[0]
    return population.attempt(selected.id)


def get_trunk_leaders(history: AttemptHistory, scorer: Callable[[StageResult], float],
                      exclude: Optional[str] = None) -> List[Attempt]:
    """Get the best attempt from each trunk, optionally excluding one trunk."""
    trunks = history.derive_trunks(scorer)
    leaders = []
    for trunk in trunks:
        leader = trunk[-1]
        if exclude is not None and leader.id == exclude:
            continue
        leaders.append(leader)
    return leaders
