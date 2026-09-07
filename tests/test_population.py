"""Population — the cached read-side view searches and selection decide from.

Two contracts: (1) derived views agree with the history's own
``derive_trunks`` / ``derive_families`` and the prior selector picks
exactly what it picked when it re-read the store per call (a golden
sequence recorded before the view existed); (2) the toolkit cache
rebuilds only when the committed set changes, on both backends.
"""

import random
from types import SimpleNamespace

from groundhog.base.types import EvaluationResult, StageResult
from groundhog.histories.folder import FolderAttemptHistory
from groundhog.templates.mock_task import MockTask
from groundhog.utils.direction import write_direction
from groundhog.utils.population import Population, PopulationView, history_fingerprint
from groundhog.utils.results import write_result
from groundhog.utils.selection import default_prior_selector, select_prior

SCORER = lambda r: r.metrics.get("score", 0)  # noqa: E731

# Recorded from select_prior on this exact tree before Population existed
# (rng seed 1234, 40 draws). Any change here is a behavior change.
GOLDEN_PICKS = ["11", "8", "3", "11", "11", "8", "8", "3", "11", "3", "3", "11",
                "3", "8", "8", "3", "3", "3", "3", "8", "11", "3", "8", "8", "8",
                "3", "8", "3", "8", "8", "8", "3", "3", "11", "8", "8", "3", "8",
                "3", "3"]


def _commit(history, direction, score, parent=None, non_promotable=False,
            success=True, metrics=None):
    ws = history.workspace(parent=parent)
    (ws.path / "solution.py").write_text(f"v{score}", encoding="utf-8")
    if direction:
        write_direction(ws.path, direction)
    r = EvaluationResult(stages={"e": StageResult(metrics=metrics or {"score": score})})
    meta = {"non_promotable": True, "strategy": "dup"} if non_promotable else {"strategy": "t", "cost": 0.5}
    write_result(ws.path, r, metadata=meta)
    return ws.commit(success=success).id


def _golden_tree(history):
    a1 = _commit(history, "rollout", 0.5)
    a2 = _commit(history, "rollout", 0.7, parent=a1)
    a3 = _commit(history, "rollout", 0.9, parent=a2)
    _commit(history, "rollout", 0.95, parent=a3, non_promotable=True)
    _commit(history, "rollout", 0.6, parent=a2)
    m1 = _commit(history, "mcts", 0.4)
    _commit(history, "mcts", 0.3, parent=m1)
    _commit(history, "mcts", 0.45, parent=m1)
    _commit(history, None, 0.3)
    _commit(history, "beam", 0.2, success=False)
    b1 = _commit(history, "beam", 0.35)
    _commit(history, "beam", 0.0, parent=b1)


def test_selection_matches_the_golden_sequence(tmp_path):
    history = FolderAttemptHistory(tmp_path)
    _golden_tree(history)
    rng = random.Random(1234)
    picks = [select_prior(history, SCORER, rng).id for _ in range(40)]
    assert picks == GOLDEN_PICKS

    # The same draws through a prebuilt population.
    population = Population.build(history, SCORER)
    rng = random.Random(1234)
    picks = [select_prior(history, SCORER, rng, population=population).id
             for _ in range(40)]
    assert picks == GOLDEN_PICKS


def test_derived_views_agree_with_the_history(tmp_path):
    history = FolderAttemptHistory(tmp_path)
    _golden_tree(history)
    population = Population.build(history, SCORER)

    assert [[n.id for n in t] for t in population.trunks()] == \
        [[a.id for a in t] for t in history.derive_trunks(SCORER)]
    assert [[n.id for n in f] for f in population.families()] == \
        [[a.id for a in f] for f in history.derive_families()]
    assert [n.id for n in population.leaders()] == ["4", "8", "9", "11"]


def test_node_facts(tmp_path):
    history = FolderAttemptHistory(tmp_path)
    _golden_tree(history)
    p = Population.build(history, SCORER)

    assert len(p) == 12 and "10" in p
    # A failed attempt keeps whatever its recorded result scores to (a fact
    # about the record) but is never among the scored (decision) set.
    assert p["10"].status == "fail" and not p["10"].done
    assert p["10"] not in p.scored()
    assert p["4"].non_promotable and p["4"].strategy == "dup"
    assert p["1"].cost == 0.5 and p["1"].depth == 0 and p["3"].depth == 2
    assert p["2"].children == ("3", "5")
    assert p.improvements("2") == 1 and p.failed_children("2") == 1
    assert p.failed_children("6") == 1          # 0.3 regressed, 0.45 improved
    assert p.failed_children("11") == 1         # a zero-score child
    assert [n.id for n in p.lineage("5")] == ["1", "2", "5"]
    assert p.parent_of("1") is None and p.roots[0].id == "1"
    assert p.best.id == "4"
    assert p.family_sizes()["rollout"] == 5 and None in p.family_sizes()
    assert p.family_sizes(only_done=False)["beam"] == 3
    assert [n.id for n in p.family_members("mcts")] == ["6", "7", "8"]
    assert p.attempt("3").id == "3"


def test_trajectory_and_since_improvement(tmp_path):
    history = FolderAttemptHistory(tmp_path)
    a = _commit(history, "x", 0.5)
    _commit(history, "x", 0.4, parent=a)
    _commit(history, "x", 0.8, parent=a)
    _commit(history, "x", 0.7, parent=a)
    _commit(history, "x", 0.1, parent=a, success=False)
    p = Population.build(history, SCORER)
    assert p.trajectory() == [0.5, 0.5, 0.8, 0.8]
    assert p.since_improvement == 1
    assert Population.build(FolderAttemptHistory(tmp_path / "empty"), SCORER).since_improvement == 0


def test_best_tie_goes_to_the_earliest(tmp_path):
    history = FolderAttemptHistory(tmp_path)
    _commit(history, "x", 0.5)
    _commit(history, "y", 0.5)
    assert Population.build(history, SCORER).best.id == "1"


def test_signature_convention(tmp_path):
    history = FolderAttemptHistory(tmp_path)
    _commit(history, "a", 0.5, metrics={"score": 0.5, "signature": [1, 0.5, 0]})
    _commit(history, "b", 0.5, metrics={"score": 0.5, "acc_by_cell": {"z": 0.1, "a": 0.9}})
    _commit(history, "c", 0.5, metrics={"score": 0.5, "signature": ["bad"]})
    _commit(history, "d", 0.5)
    p = Population.build(history, SCORER)
    assert p["1"].signature == (1.0, 0.5, 0.0)
    assert p["2"].signature == (0.9, 0.1)
    assert p["3"].signature is None and p["4"].signature is None
    assert set(p.by_signature()) == {(1.0, 0.5, 0.0), (0.9, 0.1)}


def test_unscoreable_records_are_none_not_crashes(history_factory):
    """The two sanctioned no-score shapes: a done attempt committed without
    --eval (no result.json) and a failed attempt with no solution.py."""
    from groundhog.utils.results import write_metadata
    history = history_factory()
    ws = history.workspace()
    (ws.path / "solution.py").write_text("def solve(): return 1", encoding="utf-8")
    write_metadata(ws.path, {"strategy": "manual", "no_recorded_result": True})
    no_result = ws.commit(success=True)
    ws = history.workspace()
    write_result(ws.path, EvaluationResult(
        stages={"generate": StageResult(errors={"crash": "boom"})},
        completed=False, failed_stage="generate"))
    no_code = ws.commit(success=False)

    p = Population.build(history, SCORER)
    assert p[no_result.id].score is None and p[no_result.id].done
    assert p[no_code.id].score is None and not p[no_code.id].done
    assert p.best is None and p.scored() == [] and p.trunks() != []


def test_view_rebuilds_only_when_the_committed_set_changes(history_factory,
                                                           commit_attempt):
    history = history_factory()
    tk = SimpleNamespace(task=MockTask(seed=1), history=history, through=None,
                         rng=random.Random(0))
    view = PopulationView(tk)
    assert len(view()) == 0 and view.builds == 1
    view()
    assert view.builds == 1

    first = commit_attempt(history, metrics={"score": 0.3})
    before = history_fingerprint(history)
    assert len(view()) == 1 and view.builds == 2
    commit_attempt(history, parent=first.id, metrics={"score": 0.6})
    assert history_fingerprint(history) != before
    assert len(view()) == 2 and view.builds == 3

    # A different scorer is its own entry; invalidate drops everything.
    other = lambda r: -r.metrics.get("score", 0)  # noqa: E731
    assert view(other).best.id == first.id and view.builds == 4
    view.invalidate()
    view()
    assert view.builds == 5


def test_default_selector_reads_the_cached_view(tmp_path):
    history = FolderAttemptHistory(tmp_path)
    _golden_tree(history)
    tk = SimpleNamespace(task=MockTask(seed=1), history=history, through=None,
                         rng=random.Random(1234))
    tk.population = PopulationView(tk)
    # The mock task's scorer reads "distance"; hand the view the golden scorer
    # by scoring through a toolkit whose task stage scorer is SCORER.
    tk.task = SimpleNamespace(evaluator=SimpleNamespace(
        eval_stages=lambda data, through=None: [SimpleNamespace(score=SCORER)]),
        data=None)
    picks = [default_prior_selector(tk).id for _ in range(40)]
    assert picks == GOLDEN_PICKS
    assert tk.population.builds == 1, "40 decisions, one read of the store"


def test_open_workspaces_are_never_nodes(open_workspace_alongside):
    run = open_workspace_alongside
    p = Population.build(run.history, SCORER)
    assert {n.id for n in p} == {a.id for a in run.committed}
