"""The synthetic landscape — the offline instrument for search research.

Covers the geometry (a known optimum, deterministic noise), the task
contract at its boundary, the three producers as real citizens of the
store (families, gates, metadata, cost), and the bench wiring that lets
two searches be compared on identical seeds without an LLM.
"""

import pytest

from groundhog import SimpleOptimizer, assemble_toolkit
from groundhog.base.types import StageResult
from groundhog.bench import compare, run_config
from groundhog.bench.cli import bench_group
from groundhog.bench.landscape import (
    Landscape, LandscapeCross, LandscapeFresh, LandscapeImprove, LandscapeTask,
    landscape_bench, read_genome, write_genome,
)


def test_geometry_has_a_known_optimum_and_deterministic_noise():
    ls = Landscape(5)
    assert ls.true_fitness(ls.optimum()) == pytest.approx(1.0)
    assert ls.basins[ls.best_basin].height == 1.0
    g = [0.3, 0.4, 0.5, 0.6, 0.7]
    assert ls.fitness(g) == ls.fitness(list(g))
    assert 0.0 <= ls.fitness(g) <= 1.0
    assert Landscape(5, noise=0.0).fitness(g) == pytest.approx(ls.true_fitness(g))
    assert Landscape(5).basins == ls.basins and Landscape(6).basins != ls.basins
    assert len(ls.basin_terms(g[:3])) == ls.n_basins
    assert all(w > 0 for w in ls.fresh_weights())
    assert ls.fresh_weights()[ls.best_basin] == min(ls.fresh_weights())


def test_genome_contract_is_strict(tmp_path):
    write_genome(tmp_path, [0.1, 0.2, 0.3, 0.4, 0.5])
    assert read_genome((tmp_path / "solution.py").read_text(encoding="utf-8"), 5) == \
        [0.1, 0.2, 0.3, 0.4, 0.5]
    for bad in ("x = 1", "def solve(): return [0.1]", "def solve(): return [1.5]*5",
                "def solve(): return ['a']*5", "def solve(): return [True]*5"):
        with pytest.raises(ValueError):
            read_genome(bad, 5)


def test_task_evaluates_a_workspace_and_records_a_signature(tmp_path):
    task = LandscapeTask(1)
    write_genome(tmp_path, task.landscape.optimum())
    result = task.evaluate(tmp_path)
    assert result.completed and list(result.stages) == ["smoke", "evaluate"]
    metrics = result.stages["evaluate"].metrics
    assert metrics["true_fitness"] == pytest.approx(1.0)
    assert metrics["basin"] == task.landscape.best_basin
    assert len(metrics["signature"]) == task.landscape.n_basins
    assert task.evaluate("def solve(): return 3").failed_stage == "smoke"
    stage = task.evaluator.get_stages(task.data)[-1]
    assert stage.score(StageResult(errors={"x": "y"})) == -1.0


def _bench(tmp_path, seed=2, **kwargs):
    return assemble_toolkit(LandscapeTask(seed, **kwargs), path=tmp_path, seed=seed)


def test_fresh_founds_unique_families_then_skips(tmp_path):
    tk = _bench(tmp_path, n_basins=2)
    fresh = LandscapeFresh()
    first = fresh(tk)
    second = fresh(tk)
    assert "attempt" in first and "attempt" in second
    assert fresh(tk) == {"skipped": "every basin already has a family"}
    population = tk.population()
    assert len(population) == 2
    assert {n.family for n in population} == {"basin-0", "basin-1"}
    assert all(n.done and n.strategy == "landscape_fresh" and n.cost == 1.0
               for n in population)


def test_improve_steps_locally_and_inherits_the_family(tmp_path):
    tk = _bench(tmp_path)
    LandscapeFresh()(tk)
    parent = tk.history.list()[0]
    out = LandscapeImprove(breakthrough=0.0, step=0.01)(tk)
    child = tk.history.get(out["attempt"])
    assert child.parent == parent.id
    size = tk.task.landscape.genome_size
    pg, cg = read_genome(parent.code, size), read_genome(child.code, size)
    assert max(abs(a - b) for a, b in zip(pg, cg, strict=True)) < 0.08
    assert child.metadata["move"] == "step"
    population = tk.population()
    assert population[child.id].family == population[parent.id].family


def test_breakthrough_pulls_toward_the_basin_centre(tmp_path):
    tk = _bench(tmp_path)
    LandscapeFresh()(tk)
    parent = tk.history.list()[0]
    ls = tk.task.landscape
    out = LandscapeImprove(breakthrough=1.0)(tk)
    child = tk.history.get(out["attempt"])
    pu, _ = ls.split(read_genome(parent.code, ls.genome_size))
    cu, _ = ls.split(read_genome(child.code, ls.genome_size))
    centre = ls.basins[ls.nearest_basin(pu)].centre
    assert child.metadata["move"] == "breakthrough"
    assert sum((c - x) ** 2 for c, x in zip(centre, cu, strict=True)) < \
        sum((c - x) ** 2 for c, x in zip(centre, pu, strict=True))


def test_cross_copies_the_other_family_tricks(tmp_path):
    tk = _bench(tmp_path, n_basins=3)
    cross = LandscapeCross(jitter=0.0)
    assert "skipped" in cross(tk)
    LandscapeFresh()(tk)
    assert "skipped" in cross(tk)
    LandscapeFresh()(tk)
    out = cross(tk)
    child = tk.history.get(out["attempt"])
    ls = tk.task.landscape
    parent = tk.history.get(child.parent)
    inspiration = tk.history.get(child.metadata["inspiration"])
    assert inspiration.id == out["inspiration"] != parent.id
    pu, _ = ls.split(read_genome(parent.code, ls.genome_size))
    cu, cv = ls.split(read_genome(child.code, ls.genome_size))
    _, iv = ls.split(read_genome(inspiration.code, ls.genome_size))
    assert cu == pu and cv == iv


def test_improve_and_cross_skip_on_an_empty_store(tmp_path):
    tk = _bench(tmp_path)
    assert LandscapeImprove()(tk) == {"skipped": "no prior to improve"}
    assert LandscapeCross()(tk) == {"skipped": "no prior to cross-pollinate"}


def test_producers_work_without_a_bench(tmp_path):
    """A bare namespace toolkit: no finalize, no population view, no rng."""
    from types import SimpleNamespace
    from groundhog.histories.folder import FolderAttemptHistory
    tk = SimpleNamespace(task=LandscapeTask(4, n_basins=2),
                         history=FolderAttemptHistory(tmp_path))
    LandscapeFresh()(tk)
    LandscapeFresh()(tk)
    LandscapeImprove()(tk)
    LandscapeCross()(tk)
    assert len(tk.history.list()) == 4


def test_optimizer_run_on_the_landscape_is_deterministic(tmp_path):
    def run(sub):
        tk = _bench(tmp_path / sub, seed=7)
        SimpleOptimizer(tk, strategies=[(LandscapeImprove(), 3), (LandscapeFresh(), 1)],
                        seed_strategy=LandscapeFresh()).run(n=8)
        return [n.score for n in tk.population()]

    assert run("a") == run("b")
    assert len(run("c")) == 9


def test_bench_local_search_beats_blind_restarts():
    improve = landscape_bench("improve", strategies=[(LandscapeImprove(), 1)],
                              n_iterations=30)
    fresh = landscape_bench("fresh", strategies=[(LandscapeFresh(), 1)],
                            n_iterations=30, n_basins=30)
    comparison = compare(improve, fresh, seeds=4)
    fb = comparison.metrics["final_best"]
    assert fb.wins_a > fb.wins_b and fb.mean_delta > 0
    assert comparison.a.runs[0].total_attempts == 31


def test_bench_search_factory_builds_one_search_per_seed():
    from groundhog import Plan, Search

    built = []

    class BestOnly(Search):
        def __init__(self):
            self.calls = 0

        def next(self, toolkit):
            self.calls += 1
            best = toolkit.population().best
            if best is None:
                return Plan("landscape_fresh")
            return Plan("landscape_improve", prior=best.id)

    def factory():
        s = BestOnly()
        built.append(s)
        return s

    config = landscape_bench("best-only", n_iterations=6, search_factory=factory,
                             strategies=[LandscapeImprove(), LandscapeFresh()],
                             seed_strategy=None)
    result = run_config(config, seeds=3)
    assert len(built) == 3 and all(s.calls == 6 for s in built)
    assert all(r.total_attempts == 6 for r in result.runs)
    assert run_config(config, seeds=[1]).runs[0].scores == result.runs[1].scores


CONFIG = """\
from groundhog import Plan, Search
from groundhog.bench.landscape import LandscapeFresh, LandscapeImprove, landscape_bench


class Greedy(Search):
    def next(self, toolkit):
        best = toolkit.population().best
        return Plan("landscape_fresh") if best is None else \\
            Plan("landscape_improve", prior=best.id)


def bench_config():
    return landscape_bench("{name}", n_iterations=4, search_factory=Greedy,
                           strategies=[LandscapeImprove(), LandscapeFresh()],
                           seed_strategy=None)
"""


def test_cli_bench_compare_two_searches(tmp_path, capsys):
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text(CONFIG.format(name="greedy-a"), encoding="utf-8")
    b.write_text(CONFIG.format(name="greedy-b"), encoding="utf-8")
    assert bench_group(["compare", str(a), str(b), "--seeds", "2"]) == 0
    out = capsys.readouterr().out
    assert "greedy-a" in out and "verdict:" in out
