import dataclasses

import pytest

from conftest import make_attempt
from groundhog.base.measurement import Measurement, Reading, SameAs
from groundhog.core.measurements import new_id
from groundhog.core.views import Views, score_text


@pytest.fixture
def run(run):
    run.settings.commit_measure = False
    return run


def add(run, attempt_id, values, stage="val", errors=(), protocol=None, sealed=False):
    proto = protocol or run.views().current_protocol(stage)
    m = Measurement(id=new_id("m"), attempt=attempt_id, protocol=proto,
                    readings={k: Reading(v) for k, v in values.items()}, errors=tuple(errors),
                    sealed=sealed)
    run.store.add(m)
    return m


def test_ranking_uses_mean_of_repeats_and_reports_spread(run):
    a = make_attempt(run)
    b = make_attempt(run)
    add(run, a.id, {"value": 0.5})
    add(run, a.id, {"value": 0.7})
    add(run, b.id, {"value": 0.65})
    views = run.views()
    stat = views.scores("val")[a.id]
    assert stat.score == pytest.approx(0.6)
    assert stat.n == 2 and len(stat.measurements) == 2
    assert stat.spread == pytest.approx(0.1414, abs=1e-3)
    assert [x.id for x, _ in views.ranking("val")] == [b.id, a.id]
    assert views.best("val")[0].id == b.id


def test_failed_measurements_and_none_scores_are_skipped(run):
    a = make_attempt(run)
    b = make_attempt(run)
    c = make_attempt(run)
    add(run, a.id, {"value": 0.2})
    add(run, a.id, {"value": 99.0}, errors=["crashed"])
    add(run, b.id, {"other": 1.0})
    add(run, c.id, {"value": -0.5})
    views = run.views()
    scores = views.scores("val")
    assert scores[a.id].score == 0.2 and scores[a.id].n == 1
    assert b.id not in scores
    assert [x.id for x, _ in views.ranking("val")] == [a.id, c.id]


def test_failed_attempts_cannot_lead(run):
    bad = make_attempt(run, direction=None)
    good = make_attempt(run)
    add(run, bad.id, {"value": 1.0})
    add(run, good.id, {"value": 0.1})
    assert run.views().best("val")[0].id == good.id


def test_no_scores_means_no_best(run):
    make_attempt(run)
    assert run.views().best("val") is None


def test_default_scorer_is_pass_and_ties_go_to_the_newest(run):
    from groundhog.base.task import Stage
    a = make_attempt(run)
    b = make_attempt(run)
    c = make_attempt(run)
    add(run, a.id, {"x": 1}, stage="smoke")
    add(run, b.id, {"x": 1}, stage="smoke")
    add(run, c.id, {}, stage="smoke", errors=["crashed"])
    plain = dataclasses.replace(run.task, stages=[Stage(s.name, s.fn, split=s.split)
                                                  for s in run.task.stages])
    views = Views(plain, run.history, run.store)
    assert {k: v.score for k, v in views.scores("smoke").items()} == {a.id: 1.0, b.id: 1.0}
    assert [x.id for x, _ in views.ranking("smoke")] == [b.id, a.id]


def test_tuple_scores(run):
    a = make_attempt(run)
    b = make_attempt(run)
    add(run, a.id, {"acc": 0.9, "secs": 10.0})
    add(run, a.id, {"acc": 0.9, "secs": 20.0})
    add(run, b.id, {"acc": 0.9, "secs": 5.0})
    scorer = lambda r: (r["acc"], -r["secs"])  # noqa: E731
    views = run.views()
    scores = views.scores("val", scorer)
    assert scores[a.id].score == (0.9, -15.0)
    assert [x.id for x, _ in views.ranking("val", scorer)] == [b.id, a.id]
    assert score_text(scores[a.id].score) == "(0.9, -15)"
    assert score_text(None) == "-"


def test_trunks_follow_improving_chains(run):
    root = make_attempt(run, value=0.1)
    up1 = make_attempt(run, value=0.2, parent=root.id)
    up2 = make_attempt(run, value=0.3, parent=up1.id)
    down = make_attempt(run, value=0.0, parent=root.id)
    unscored = make_attempt(run, value=0.9, parent=up2.id)
    for a, v in ((root, 0.1), (up1, 0.2), (up2, 0.3), (down, 0.05)):
        add(run, a.id, {"value": v})
    trunks = run.views().trunks("val")
    assert [[a.id for a in t] for t in trunks] == [[root.id, up1.id, up2.id]]
    assert unscored.id not in {a.id for t in trunks for a in t}
    assert run.views().trunks("val", margin=0.5) == []


def test_families_split_where_core_direction_changes(run):
    a = make_attempt(run, direction="alpha")
    a2 = make_attempt(run, parent=a.id, direction="alpha", value=0.6)
    b = make_attempt(run, parent=a2.id, direction="beta", declare="switch", value=0.7)
    b2 = make_attempt(run, parent=b.id, direction="beta", value=0.8)
    c = make_attempt(run, direction="gamma")
    views = run.views()
    assert views.family_root(b2).id == b.id
    fams = {root: sorted(x.seq for x in members) for root, members in views.families().items()}
    assert fams == {a.id: [a.seq, a2.seq], b.id: [b.seq, b2.seq], c.id: [c.seq]}


def test_same_as_makes_old_protocol_comparable(run):
    a = make_attempt(run)
    b = make_attempt(run)
    current = run.views().current_protocol("val")
    old = dataclasses.replace(current, evaluator="old-evaluator")
    add(run, a.id, {"value": 0.9}, protocol=old)
    add(run, b.id, {"value": 0.4})
    assert set(run.views().scores("val")) == {b.id}
    assert set(Views(run.task, run.history, run.store, parts=("stage", "data")).scores("val")) == {a.id, b.id}
    run.store.declare_same(SameAs("evaluator", "old-evaluator", current.evaluator, "rename only"))
    assert run.views().best("val")[0].id == a.id


def test_same_as_is_per_part(run):
    a = make_attempt(run)
    current = run.views().current_protocol("val")
    add(run, a.id, {"value": 0.9}, protocol=dataclasses.replace(current, data="old-data"))
    run.store.declare_same(SameAs("evaluator", "old-data", current.data, "wrong part"))
    assert run.views().scores("val") == {}
