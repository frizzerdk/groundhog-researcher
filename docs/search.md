# Search — deciding what runs next

The optimizer loop is three steps: **ask the search**, **run the plan**,
**account the result**. Everything about *what* runs — which strategy,
with what config, on which prior — is one decision, and that decision is
a `Search` (`base/search.py`). Strategies still own *how* an attempt is
produced; the search owns *which* attempt is worth producing.

```
SimpleOptimizer.run(n)
    for each iteration:
        plan = queue item (if any)  else  search.next(toolkit)
        if plan is None: stop                     # the search ended the run
        strategy = plan.strategy (name → registry, or the instance itself)
        with toolkit.get_prior pinned to plan.prior:   # only when a prior was planned
            strategy(toolkit, config=plan.config)
        account cost / best / console
```

## The contract

```python
@dataclass(frozen=True)
class Plan:
    strategy: str | Strategy       # a registered name, or the instance
    config: dict | None = None     # call-time override, in the strategy's own vocabulary
    prior: str | None = None       # attempt id to build on; None = the strategy chooses
    reason: str = ""               # one line, logged as "[search] ..."

class Search(ABC):
    def next(self, toolkit) -> Plan | None: ...
```

- **Prior pinning** is how a plan reaches a strategy that has never heard
  of searches. Strategies ask `toolkit.get_prior(toolkit)`; for the
  duration of a planned call that returns the planned attempt, then the
  original selector is restored. A plan with `prior=None` changes nothing.
  (A strategy that ignores `get_prior`, like the fresh ones, ignores the
  pin too — pin priors only on strategies that build on one.)
- **Names resolve against the registry** the optimizer builds from
  `strategies=` and `extras=`: the declared `Strategy.name`, the class
  name, and its snake_case. An unknown name raises — a search naming a
  strategy that is not there is a configuration error, not an attempt
  failure. An unknown *prior* id is printed as an error for that
  iteration and the run continues.
- **The queue wins.** A waiting `queue.json` item (human guidance,
  `PlanApproaches`) runs before the search is consulted. The rotation's
  cursor does not advance for queue-served iterations.
- **`None` ends the run.** A budget, a score target, or "nothing left to
  try" belongs in the search, not in the loop.
- **Seeding stays with the optimizer.** `seed_strategy` still runs once on
  an empty store before the first `next()`; a search that wants to own
  the first move takes `seed_strategy=None`.

## The default: `RotationSearch`

`SimpleOptimizer(toolkit, strategies=[(Improve(), 14), (CrossPollinate(), 5),
(FreshApproach(), 1)])` installs `RotationSearch` over that 20-slot
schedule. Its plans never name a prior — each strategy keeps its own
selection through `toolkit.get_prior` (the potential-weighted default in
`utils/selection.py`). The schedule cursor is persisted in
`rotation_state.json` in the run dir so chunked `groundhog run` calls
continue the rotation; see `searches/rotation.py`.

## Writing a search

A search decides from the **population view** — `toolkit.population()`,
the run read once into plain records and rebuilt only when the committed
set changes (`utils/population.py`). Decide from it, not from
`history.list()`, so a decision costs a dict walk rather than a re-read of
every attempt:

```python
from groundhog import Plan, Search

class ImproveOrFresh(Search):
    """Exploit the best while it keeps improving; found a new family once
    `patience` attempts have passed without one."""

    def __init__(self, patience=3):
        self.patience = patience

    def next(self, toolkit):
        population = toolkit.population()
        best = population.best
        if best is None or population.since_improvement >= self.patience:
            return Plan("fresh_approach", reason="stalled: found a new family")
        return Plan("improve", prior=best.id,
                    reason=f"improve best {best.id} ({best.score:.3f})")

optimizer = SimpleOptimizer(build_toolkit(),
                            strategies=[Improve(), FreshApproach(mode="different")],
                            seed_strategy=FreshApproach(mode="blank"),
                            search=ImproveOrFresh())
```

What the population answers, per node and for the whole run:

| question | where |
|---|---|
| score, status, family, strategy, cost, depth | `Node` fields |
| how many children failed to beat this node (REx's *N*) | `population.failed_children(id)` |
| children that did beat it | `population.improvements(id)` |
| the best, the best-so-far curve, attempts since the last improvement | `.best`, `.trajectory()`, `.since_improvement` |
| families and their sizes, trunks and their tips | `.families()`, `.family_sizes()`, `.trunks()`, `.leaders()` |
| behavioral signature groups | `.by_signature()` (see the convention in the module doc) |
| the backing `Attempt` for a node | `.attempt(id)` |

Store-derive rule for searches: anything a decision depends on should be
re-derivable from the tree. Counters that live only on the search object
are lost on restart and invisible to a second process; the population
makes the tree cheap enough that there is no reason to keep them.

## Measuring a search

`groundhog bench` compares two configs on identical seeds. Give a config
a `search_factory` (a fresh search per seed, so no policy state leaks
between seeds) and run it on the synthetic landscape — the deterministic,
LLM-free task built for exactly this (`docs/benchmarking.md`):

```python
from groundhog.bench.landscape import LandscapeFresh, LandscapeImprove, landscape_bench

def bench_config():
    return landscape_bench("improve-or-fresh",
                           strategies=[LandscapeImprove(), LandscapeFresh()],
                           search_factory=lambda: ImproveOrFresh(patience=3),
                           seed_strategy=None)
```

```bash
groundhog bench compare rotation.py improve_or_fresh.py --seeds 20
```
