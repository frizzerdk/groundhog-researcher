"""Synthetic landscape — a seedable task plus simulated producers for search research.

The mock task is one number and the mock strategy samples it uniformly, so
there is nothing for a search policy to be smart about. This module is the
instrument the search layer is measured with: a fitness landscape with the
shape real optimization runs have, and producers whose output depends on
the parent the way an LLM's does. Everything is deterministic per seed and
costs no API calls — hundreds of seeds run in seconds.

The landscape
-------------
A genome is ``position_dims + trick_dims`` floats in [0, 1]. Fitness is

    f(u, v) = max_b height_b * exp(-|u - centre_b|^2 / 2 width_b^2)
              * exp(-|v - tricks*|^2 / 2 trick_width^2)

- ``u`` (position) selects a BASIN: several local optima of different
  heights, one of height 1.0 (the global optimum), each with its own
  width. Which basin a candidate climbs is its *family* — fresh attempts
  write ``core_direction.md`` as ``basin-<b>``.
- ``v`` (tricks) is a basin-independent multiplier with one shared
  optimum: the "techniques" any family can adopt, and what
  cross-pollination transfers between families.
- Saturation is built in (a Gaussian flattens near its peak), so a
  lineage's gains shrink as it climbs — plateaus are real, not scripted.
- Measurement noise is Gaussian, fixed per genome (hashed from the seed
  and the genome), so re-evaluating a candidate is reproducible.
- The global optimum is rare under fresh sampling: fresh weights fall with
  basin height, so finding the best basin needs exploration, not luck.

The producers
-------------
Three ``Strategy`` implementations that follow the full loop (prior →
workspace → write → evaluate → standard finish), so gates, families,
metadata, and cost accounting all behave exactly as for LLM strategies:

- ``LandscapeImprove`` — a local step from the prior (``toolkit.get_prior``),
  with a small chance of a *breakthrough* jump toward the basin centre.
- ``LandscapeFresh`` — founds a new family in a basin no attempt has
  visited; skips when every basin is founded.
- ``LandscapeCross`` — keeps the parent's position and copies the tricks
  of the best attempt in a different family.

``landscape_bench`` wraps a setup as a ``BenchConfig``; pass
``search_factory=`` to compare search policies on identical seeds.
"""

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

from groundhog.base.strategy import Strategy, StrategyConfig, param
from groundhog.base.types import (
    Context, Data, EvalStage, Evaluator, StageResult, Task,
)


# --- geometry ------------------------------------------------------------

@dataclass(frozen=True)
class Basin:
    centre: Tuple[float, ...]
    height: float
    width: float


class Landscape:
    """The hidden geometry — built from a seed, never mutated."""

    def __init__(self, seed: int = 0, *, n_basins: int = 8, position_dims: int = 3,
                 trick_dims: int = 2, noise: float = 0.02, min_height: float = 0.4,
                 trick_width: float = 0.4):
        if n_basins < 1:
            raise ValueError("n_basins must be >= 1")
        rng = random.Random(f"groundhog-landscape:{seed}")
        self.seed = seed
        self.position_dims = position_dims
        self.trick_dims = trick_dims
        self.noise = noise
        self.trick_width = trick_width
        heights = [1.0] + [rng.uniform(min_height, 0.9) for _ in range(n_basins - 1)]
        rng.shuffle(heights)
        self.basins = [
            Basin(centre=tuple(rng.uniform(0.1, 0.9) for _ in range(position_dims)),
                  height=h, width=rng.uniform(0.15, 0.3))
            for h in heights
        ]
        self.trick_optimum = tuple(rng.uniform(0.2, 0.8) for _ in range(trick_dims))

    @property
    def n_basins(self) -> int:
        return len(self.basins)

    @property
    def genome_size(self) -> int:
        return self.position_dims + self.trick_dims

    @property
    def best_basin(self) -> int:
        return max(range(self.n_basins), key=lambda b: self.basins[b].height)

    def split(self, genome: Sequence[float]) -> Tuple[List[float], List[float]]:
        genome = list(genome)
        return genome[:self.position_dims], genome[self.position_dims:]

    def basin_terms(self, position: Sequence[float]) -> List[float]:
        """Per-basin proximity in (0, 1] — the behavioral signature."""
        return [math.exp(-_sqdist(position, b.centre) / (2 * b.width ** 2))
                for b in self.basins]

    def nearest_basin(self, position: Sequence[float]) -> int:
        terms = self.basin_terms(position)
        return max(range(self.n_basins), key=lambda b: terms[b])

    def trick_term(self, tricks: Sequence[float]) -> float:
        return math.exp(-_sqdist(tricks, self.trick_optimum) / (2 * self.trick_width ** 2))

    def true_fitness(self, genome: Sequence[float]) -> float:
        u, v = self.split(genome)
        terms = self.basin_terms(u)
        basin = max(self.basins[b].height * terms[b] for b in range(self.n_basins))
        return basin * self.trick_term(v)

    def fitness(self, genome: Sequence[float]) -> float:
        """Measured fitness: the truth plus noise fixed per genome, clipped to [0, 1]."""
        key = f"{self.seed}:" + ",".join(f"{x:.9f}" for x in genome)
        noise = random.Random(key).gauss(0.0, self.noise) if self.noise else 0.0
        return min(1.0, max(0.0, self.true_fitness(genome) + noise))

    def fresh_weights(self) -> List[float]:
        """Sampling weight per basin for a fresh start — high basins are rare."""
        return [(1.0 - b.height) ** 2 + 0.05 for b in self.basins]

    def optimum(self) -> List[float]:
        """A genome with true fitness exactly 1.0."""
        return list(self.basins[self.best_basin].centre) + list(self.trick_optimum)


def _sqdist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b, strict=True))


def _clip(x: float) -> float:
    return min(1.0, max(0.0, x))


# --- the solution file -----------------------------------------------------

def write_genome(path, genome: Sequence[float]) -> None:
    body = ", ".join(repr(float(x)) for x in genome)
    (Path(path) / "solution.py").write_text(
        f"def solve():\n    return [{body}]\n", encoding="utf-8")


def read_genome(code: str, size: int) -> List[float]:
    """Parse ``solve()``'s genome; raises on any deviation from the contract."""
    namespace: dict = {}
    exec(code, namespace)
    if "solve" not in namespace:
        raise ValueError("no solve() function defined")
    genome = namespace["solve"]()
    if not isinstance(genome, (list, tuple)) or len(genome) != size:
        raise ValueError(f"solve() must return {size} numbers, got {genome!r}")
    out = []
    for x in genome:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"genome entry {x!r} is not a number")
        if not 0.0 <= x <= 1.0:
            raise ValueError(f"genome entry {x!r} is outside [0, 1]")
        out.append(float(x))
    return out


def _code_of(code_or_path) -> str:
    if isinstance(code_or_path, str):
        return code_or_path
    return (Path(code_or_path) / "solution.py").read_text(encoding="utf-8")


# --- the task ---------------------------------------------------------------

class LandscapeData(Data):
    def __init__(self, landscape: Landscape):
        self._landscape = landscape

    def _describe(self) -> dict:
        return {"genome_size": self._landscape.genome_size,
                "position_dims": self._landscape.position_dims,
                "trick_dims": self._landscape.trick_dims,
                "n_basins": self._landscape.n_basins}

    def get_train(self):
        return self._describe()

    def get_test(self):
        return self._describe()


class LandscapeContext(Context):
    def __init__(self, landscape: Landscape):
        self._landscape = landscape

    def get_brief(self):
        return (f"Write solve() returning {self._landscape.genome_size} floats in "
                f"[0, 1] that maximize a hidden multimodal fitness.")

    def get_extended(self):
        return (f"The first {self._landscape.position_dims} entries pick a basin "
                f"(one of {self._landscape.n_basins} local optima); the last "
                f"{self._landscape.trick_dims} are shared tricks with one global "
                f"optimum. Fitness is measured with noise.")


class LandscapeEvaluator(Evaluator):
    def __init__(self, landscape: Landscape):
        self.landscape = landscape

    def evaluate(self, code_or_path, data) -> StageResult:
        try:
            genome = read_genome(_code_of(code_or_path), self.landscape.genome_size)
        except Exception as e:  # noqa: BLE001 — task contract: errors -> StageResult
            return StageResult(errors={"genome": str(e)})
        ls = self.landscape
        u, v = ls.split(genome)
        terms = ls.basin_terms(u)
        basin = ls.nearest_basin(u)
        return StageResult(metrics={
            "fitness": ls.fitness(genome),
            "true_fitness": ls.true_fitness(genome),
            "basin": basin,
            "distance": math.sqrt(_sqdist(u, ls.basins[basin].centre)),
            "tricks": ls.trick_term(v),
            "signature": terms,
        })

    def _smoke(self, code_or_path) -> StageResult:
        try:
            read_genome(_code_of(code_or_path), self.landscape.genome_size)
        except Exception as e:  # noqa: BLE001 — task contract: errors -> StageResult
            return StageResult(errors={"genome": str(e)})
        return StageResult(metrics={"valid": 1.0})

    @staticmethod
    def _fitness_scorer(result: StageResult) -> float:
        if result.errors:
            return -1.0
        return float(result.metrics.get("fitness", 0.0))

    def get_stages(self, data):
        return [
            EvalStage("smoke", "genome parses and has the right shape",
                      self._smoke, scorer=lambda r: 0.0 if r.errors else 1.0),
            EvalStage("evaluate", "noisy fitness on the hidden landscape",
                      lambda cp, d=data: self.evaluate(cp, d),
                      scorer=self._fitness_scorer),
        ]


class LandscapeTask(Task):
    """``LandscapeTask(seed, **Landscape kwargs)`` — a fresh landscape per seed."""

    def __init__(self, seed: int = 0, **landscape_kwargs):
        landscape = Landscape(seed, **landscape_kwargs)
        super().__init__(data=LandscapeData(landscape),
                         context=LandscapeContext(landscape),
                         evaluator=LandscapeEvaluator(landscape),
                         name=f"Landscape[{seed}]")

    @property
    def landscape(self) -> Landscape:
        return self.evaluator.landscape


# --- the producers ----------------------------------------------------------

@dataclass
class ProducerConfig(StrategyConfig):
    cost: float = param(1.0, "Abstract cost charged per call, recorded in attempt metadata")


@dataclass
class ImproveProducerConfig(ProducerConfig):
    step: float = param(0.1, "Std-dev of the per-dimension local perturbation")
    breakthrough: float = param(
        0.1, "Probability the step is a jump toward the basin centre instead")


@dataclass
class FreshProducerConfig(ProducerConfig):
    spread: float = param(1.5, "Start this many basin widths from the centre")


@dataclass
class CrossProducerConfig(ProducerConfig):
    jitter: float = param(0.01, "Std-dev of the noise on the copied tricks")


class _LandscapeProducer(Strategy):
    """Shared loop: propose → workspace → write → evaluate → standard finish."""

    Config = ProducerConfig

    def __call__(self, toolkit, config=None):
        cfg = self._resolve_config(config)
        landscape = toolkit.task.evaluator.landscape
        rng = toolkit.rng if hasattr(toolkit, "rng") else random.Random()
        proposal = self._propose(toolkit, cfg, landscape, rng)
        if isinstance(proposal, dict):
            return proposal
        prior, genome, direction, extra = proposal
        ws = toolkit.history.workspace(parent=prior.id if prior else None)
        toolkit.history.seed_from_parent(ws, prior)
        write_genome(ws.path, genome)
        if direction is not None:
            from groundhog.utils.direction import write_direction
            write_direction(ws.path, direction)
        result = toolkit.task.evaluate(ws.path, through=getattr(toolkit, "through", None))
        attempt = self._finish(toolkit, ws, result, prior, cfg, extra)
        return {"attempt": attempt.id, "prior": prior.id if prior else None,
                "strategy": self.name, **extra}

    def _propose(self, toolkit, cfg, landscape, rng):
        raise NotImplementedError

    def _finish(self, toolkit, ws, result, prior, cfg, extra):
        metadata = {"strategy": self.name, "prior": prior.id if prior else None,
                    "cost": cfg.cost, **extra}
        if hasattr(toolkit, "finalize"):
            return toolkit.finalize(ws, result, prior, metadata=metadata)
        from groundhog.utils.results import write_result
        write_result(ws.path, result, metadata=metadata)
        return ws.commit(success=result.completed)

    @staticmethod
    def _scorer(toolkit):
        from groundhog.utils.selection import scorer_for
        return scorer_for(toolkit.task, getattr(toolkit, "through", None))

    def _prior(self, toolkit):
        if hasattr(toolkit, "get_prior"):
            return toolkit.get_prior(toolkit)
        return toolkit.history.best(self._scorer(toolkit))

    def _population(self, toolkit):
        view = getattr(toolkit, "population", None)
        if callable(view):
            return view()
        from groundhog.utils.population import Population
        return Population.build(toolkit.history, self._scorer(toolkit))

    @staticmethod
    def _genome_of(attempt, landscape) -> List[float]:
        return read_genome(attempt.code, landscape.genome_size)


class LandscapeImprove(_LandscapeProducer):
    """A local step from the prior; occasionally a breakthrough toward the centre."""

    Config = ImproveProducerConfig

    def _propose(self, toolkit, cfg, landscape, rng):
        prior = self._prior(toolkit)
        if prior is None:
            return {"skipped": "no prior to improve"}
        u, v = landscape.split(self._genome_of(prior, landscape))
        if rng.random() < cfg.breakthrough:
            centre = landscape.basins[landscape.nearest_basin(u)].centre
            pull = rng.uniform(0.5, 1.0)
            u = [_clip(x + (c - x) * pull) for x, c in zip(u, centre, strict=True)]
            kind = "breakthrough"
        else:
            u = [_clip(x + rng.gauss(0.0, cfg.step)) for x in u]
            kind = "step"
        v = [_clip(x + rng.gauss(0.0, cfg.step)) for x in v]
        return prior, u + v, None, {"move": kind}


class LandscapeFresh(_LandscapeProducer):
    """Found a new family in a basin no attempt has visited yet."""

    Config = FreshProducerConfig

    def _propose(self, toolkit, cfg, landscape, rng):
        founded = {n.family for n in self._population(toolkit) if n.family}
        open_basins = [b for b in range(landscape.n_basins)
                       if f"basin-{b}" not in founded]
        if not open_basins:
            return {"skipped": "every basin already has a family"}
        weights = landscape.fresh_weights()
        basin = rng.choices(open_basins, weights=[weights[b] for b in open_basins], k=1)[0]
        b = landscape.basins[basin]
        u = [_clip(c + rng.gauss(0.0, cfg.spread * b.width)) for c in b.centre]
        v = [rng.random() for _ in range(landscape.trick_dims)]
        return None, u + v, f"basin-{basin}", {"basin": basin}


class LandscapeCross(_LandscapeProducer):
    """Keep the parent's position, adopt the tricks of another family's best."""

    Config = CrossProducerConfig

    def _propose(self, toolkit, cfg, landscape, rng):
        prior = self._prior(toolkit)
        if prior is None:
            return {"skipped": "no prior to cross-pollinate"}
        population = self._population(toolkit)
        own = population[prior.id].family if prior.id in population else None
        rivals = [n for n in population.scored() if n.family != own]
        if not rivals:
            return {"skipped": "no other family to borrow tricks from"}
        inspiration = max(rivals, key=lambda n: n.score)
        u, _ = landscape.split(self._genome_of(prior, landscape))
        _, tricks = landscape.split(
            self._genome_of(population.attempt(inspiration.id), landscape))
        v = [_clip(x + rng.gauss(0.0, cfg.jitter)) for x in tricks]
        return prior, u + v, None, {"inspiration": inspiration.id}


# --- bench wiring -------------------------------------------------------------

def landscape_bench(name: str, *, strategies=None, n_iterations: int = 40,
                    search_factory=None, seed_strategy="fresh", **landscape_kwargs):
    """A ``BenchConfig`` on the landscape.

    ``strategies`` defaults to a 6/2/2 improve/cross/fresh rotation;
    ``seed_strategy="fresh"`` founds the first family (``None`` disables
    seeding). ``landscape_kwargs`` go to ``Landscape`` for every seed.
    """
    from groundhog.bench.runner import BenchConfig
    if strategies is None:
        strategies = [(LandscapeImprove(), 6), (LandscapeCross(), 2), (LandscapeFresh(), 2)]
    if seed_strategy == "fresh":
        seed_strategy = LandscapeFresh()
    return BenchConfig(
        name=name,
        task_factory=lambda seed: LandscapeTask(seed, **landscape_kwargs),
        strategies=strategies,
        n_iterations=n_iterations,
        seed_strategy=seed_strategy,
        search_factory=search_factory,
    )
