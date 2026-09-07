"""The Search seam: the optimizer asks a Search what to run next.

A Plan names the strategy (registered name or instance), a config, and
optionally the prior; the optimizer pins ``toolkit.get_prior`` to the
planned prior for that call so strategies obey without knowing. The
default search is the historical rotation (covered by
test_rotation_cursor.py); these tests cover everything a custom search
can do and the ways it can be wrong.
"""

import pytest

from groundhog import (
    Plan, RotationSearch, Search, SimpleOptimizer, assemble_toolkit,
)
from groundhog.bench.landscape import (
    LandscapeFresh, LandscapeImprove, LandscapeTask,
)
from groundhog.templates.mock_strategy import MockStrategy
from groundhog.templates.mock_task import MockTask
from groundhog.tools.queue import add as queue_add


class Recorder(MockStrategy):
    """MockStrategy that records which prior the toolkit handed it."""

    name = "recorder"

    def __init__(self):
        self.seen = []

    def _select_prior(self, toolkit):
        prior = super()._select_prior(toolkit)
        self.seen.append(prior.id if prior else None)
        return prior


class Scripted(Search):
    """Replays a list of plans, then ends the run."""

    def __init__(self, plans):
        self.plans = list(plans)
        self.calls = 0

    def next(self, toolkit):
        self.calls += 1
        return self.plans.pop(0) if self.plans else None


def _toolkit(tmp_path, seed=1):
    return assemble_toolkit(MockTask(seed=seed), path=tmp_path, seed=seed)


def _seed_history(tk, n=2):
    for _ in range(n):
        MockStrategy()(tk)
    return [a.id for a in tk.history.list()]


def test_default_search_is_the_rotation(tmp_path):
    opt = SimpleOptimizer(_toolkit(tmp_path), strategies=[(MockStrategy(), 2)],
                          seed_strategy=None)
    assert isinstance(opt.search, RotationSearch)
    assert len(opt.search.schedule) == 2


def test_plan_prior_pins_get_prior_for_that_call_only(tmp_path):
    tk = _toolkit(tmp_path)
    first, second = _seed_history(tk)
    original = tk.get_prior
    rec = Recorder()
    search = Scripted([Plan("recorder", prior=first),
                       Plan("recorder"),
                       Plan("recorder", prior=first)])
    SimpleOptimizer(tk, strategies=[rec], seed_strategy=None,
                    search=search).run(n=3)

    assert rec.seen[0] == first
    assert rec.seen[2] == first
    # The unpinned call asked the toolkit's own selector, whatever it chose.
    assert rec.seen[1] in {first, second} | {a.id for a in tk.history.list()}
    assert tk.get_prior is original, "pin leaked past its call"
    assert len(tk.history.list()) == 5
    assert [a.parent for a in tk.history.list()][2] == first


def test_plan_strategy_may_be_an_instance(tmp_path):
    tk = _toolkit(tmp_path)
    rec = Recorder()
    SimpleOptimizer(tk, seed_strategy=None,
                    search=Scripted([Plan(rec), Plan(rec)])).run(n=5)
    assert len(rec.seen) == 2


def test_unknown_strategy_name_is_a_search_error(tmp_path):
    tk = _toolkit(tmp_path)
    opt = SimpleOptimizer(tk, strategies=[Recorder()], seed_strategy=None,
                          search=Scripted([Plan("nope")]))
    with pytest.raises(ValueError, match="unknown strategy 'nope'.*recorder"):
        opt.run(n=1)


def test_search_returning_none_ends_the_run_early(tmp_path, capsys):
    tk = _toolkit(tmp_path)
    rec = Recorder()
    search = Scripted([Plan("recorder"), Plan("recorder")])
    SimpleOptimizer(tk, strategies=[rec], seed_strategy=None,
                    search=search).run(n=10)
    assert len(tk.history.list()) == 2
    assert search.calls == 3
    assert "no next plan" in capsys.readouterr().out


def test_unknown_prior_is_loud_but_not_fatal(tmp_path, capsys):
    tk = _toolkit(tmp_path)
    rec = Recorder()
    search = Scripted([Plan("recorder", prior="does-not-exist"), Plan("recorder")])
    SimpleOptimizer(tk, strategies=[rec], seed_strategy=None,
                    search=search).run(n=2)
    out = capsys.readouterr().out
    assert "unknown prior 'does-not-exist'" in out
    assert len(tk.history.list()) == 1


def test_plan_reason_and_config_reach_the_run(tmp_path, capsys):
    tk = _toolkit(tmp_path)
    seen_config = []

    class ConfigAware(MockStrategy):
        name = "aware"

        def __call__(self, toolkit, config=None):
            seen_config.append(config)
            return super().__call__(toolkit, config)

    search = Scripted([Plan("aware", config={"k": 1}, reason="because")])
    SimpleOptimizer(tk, strategies=[ConfigAware()], seed_strategy=None,
                    search=search).run(n=1)
    assert seen_config == [{"k": 1}]
    assert "[search] because" in capsys.readouterr().out


def test_queue_item_wins_over_the_search(tmp_path):
    tk = _toolkit(tmp_path)
    order = []

    class Tagged(MockStrategy):
        def __init__(self, tag):
            self.tag = tag
            self.name = tag

        def __call__(self, toolkit, config=None):
            order.append(self.tag)
            return super().__call__(toolkit, config)

    search = Scripted([Plan("s"), Plan("s"), Plan("s")])
    queue_add(tmp_path, "q", source="user")
    SimpleOptimizer(tk, strategies=[Tagged("s")], extras=[Tagged("q")],
                    seed_strategy=None, search=search).run(n=2)
    assert order == ["q", "s"]
    assert search.calls == 1, "queue-served iterations never consult the search"


def test_bare_strategies_are_accepted_in_the_schedule(tmp_path):
    tk = _toolkit(tmp_path)
    a, b = Recorder(), Recorder()
    opt = SimpleOptimizer(tk, strategies=[a, (b, 2)], seed_strategy=None)
    assert opt.search.schedule == [a, b, b]


def test_header_names_a_custom_search(tmp_path, capsys):
    tk = _toolkit(tmp_path)
    SimpleOptimizer(tk, strategies=[Recorder()], seed_strategy=None,
                    search=Scripted([])).run(n=1)
    assert "search=Scripted over Recorder" in capsys.readouterr().out


def test_parallel_workers_honor_pinned_priors(tmp_path):
    tk = _toolkit(tmp_path)
    root = _seed_history(tk, n=1)[0]
    plans = [Plan("mock", prior=root, reason=f"child {i}") for i in range(6)]
    strategy = MockStrategy()
    strategy.name = "mock"
    SimpleOptimizer(tk, strategies=[strategy], seed_strategy=None,
                    search=Scripted(plans), concurrency=3).run(n=6)
    attempts = tk.history.list()
    assert len(attempts) == 7
    assert all(a.parent == root for a in attempts if a.id != root)


class ImproveOrFresh(Search):
    """The doc example: exploit the best while it keeps improving, found a
    new family after ``patience`` attempts without improvement. Every fact
    it needs comes from the population view, so a resumed run decides
    identically."""

    def __init__(self, patience=3):
        self.patience = patience

    def next(self, toolkit):
        population = toolkit.population()
        best = population.best
        if best is None or population.since_improvement >= self.patience:
            return Plan("landscape_fresh", reason="stalled: found a new family")
        return Plan("landscape_improve", prior=best.id,
                    reason=f"improve best {best.id} ({best.score:.3f})")


def test_population_driven_search_end_to_end(tmp_path):
    tk = assemble_toolkit(LandscapeTask(3, n_basins=4), path=tmp_path, seed=3)
    opt = SimpleOptimizer(tk, strategies=[LandscapeImprove(), LandscapeFresh()],
                          seed_strategy=None, search=ImproveOrFresh(patience=2))
    opt.run(n=25)
    population = tk.population()
    strategies = {n.strategy for n in population}
    assert strategies == {"landscape_improve", "landscape_fresh"}
    assert len(population.families()) >= 2
    improves = [n for n in population if n.strategy == "landscape_improve"]
    # Every improve was planned on the then-best, so each has a parent.
    assert all(n.parent is not None for n in improves)


def test_parallel_run_accounts_workers_in_flight_when_the_search_ends(tmp_path, capsys):
    """``None`` from the search stops dispatching; workers already running
    still finish and are accounted before the run ends."""
    tk = _toolkit(tmp_path)
    strategy = MockStrategy()
    search = Scripted([Plan(strategy) for _ in range(4)])
    SimpleOptimizer(tk, seed_strategy=None, search=search,
                    concurrency=3).run(n=20)
    out = capsys.readouterr().out
    assert len(tk.history.list()) == 4
    assert search.calls == 5
    assert "no next plan" in out
