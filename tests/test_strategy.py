import json
import os
import random
import threading
from pathlib import Path

import pytest

from conftest import make_attempt
from groundhog.base.agent import AgentBackend, AgentEvent, AgentResult
from groundhog.base.history import DONE, FAILED
from groundhog.core.run import CORE_DIRECTION
from groundhog.loop import loop
from groundhog.strategies.agent import REFLECT, AgentAttempt


class FakeAgent(AgentBackend):
    """Edits solution.py, calls the eval and note tools host-side, reports cost via events."""

    name = "fake"

    def __init__(self, value=0.9, ok=True, cost=0.25, error=None):
        self.value = value
        self.ok = ok
        self.cost = cost
        self.error = error
        self.specs = []
        self.tool_outputs = []
        self.reads = []
        self._lock = threading.Lock()
        self._n = 0

    def run(self, spec):
        with self._lock:
            self.specs.append(spec)
            self._n += 1
            n = self._n
        tools = {t.name: t for t in spec.tools}
        if spec.resume and spec.goal == REFLECT:
            tools["note"].fn(["reflection: value went up"])
            spec.on_event(AgentEvent("result", {"ok": True}, cost_usd=self.cost))
            return AgentResult(ok=True, text="reflected: raised VALUE", session_id=spec.session_id)
        if spec.resume:
            tools["note"].fn(["another round"])
            spec.on_event(AgentEvent("result", {"ok": True}, cost_usd=self.cost))
            return AgentResult(ok=True, text="round done", session_id=spec.session_id)
        if self.error:
            raise self.error
        ws = Path(spec.workspace)
        for ref in spec.readable:
            self.reads.append((ref, (Path(ref) / "solution.py").read_text(encoding="utf-8")))
        (ws / "solution.py").write_text(f"VALUE = {self.value}\n", encoding="utf-8")
        if not (ws / CORE_DIRECTION).exists():
            (ws / CORE_DIRECTION).write_text(f"direction number {n}\n", encoding="utf-8")
        self.tool_outputs.append(tools["eval"].fn([]))
        tools["note"].fn([f"set VALUE to {self.value}"])
        spec.on_event(AgentEvent("text", {"text": "working"}))
        spec.on_event(AgentEvent("result", {"ok": self.ok}, cost_usd=self.cost))
        return AgentResult(ok=self.ok, text="set VALUE", error="" if self.ok else "the CLI crashed",
                           session_id=spec.session_id)


class PickBest:
    def pick(self, views, stage, rng):
        best = views.best(stage)
        return best[0] if best else None


def kit(run, **agent_kw):
    return run.toolkit(agent=FakeAgent(**agent_kw), select=PickBest(), rng=random.Random(0))


@pytest.fixture
def toolkit(run):
    return kit(run)


def notes_of(run, a):
    raw = run.history.read(a.id, ".attempt/log.jsonl").decode("utf-8")
    return [e["payload"]["text"] for e in map(json.loads, raw.splitlines()) if e["kind"] == "note"]


def test_fresh_attempt(run, toolkit):
    a = AgentAttempt(mode="fresh", rounds=1)(toolkit)
    assert a.status == DONE and a.parent is None and a.producer == "agent-fresh"
    assert a.core_direction == "direction number 1"
    assert a.meta["mode"] == "fresh"
    assert len(notes_of(run, a)) == 2
    assert a.cost_usd == pytest.approx(0.5)
    assert run.views().scores("val")[a.id].score == 0.9
    out = toolkit.agent.tool_outputs[0]
    assert "[smoke]" in out and "[val] score=0.9" in out
    work, reflect = toolkit.agent.specs
    assert not work.resume and reflect.resume and reflect.session_id == work.session_id
    assert "Start a NEW approach" in work.goal


def test_fresh_attempt_is_shown_existing_directions(run, toolkit):
    make_attempt(run, direction="nearest neighbour")
    AgentAttempt(mode="fresh", rounds=1)(toolkit)
    assert "- nearest neighbour" in toolkit.agent.specs[0].goal


def test_refine_builds_on_selected_prior(run, toolkit):
    low = make_attempt(run, value=0.2, direction="low")
    high = make_attempt(run, value=0.6, direction="high")
    a = AgentAttempt(mode="refine", reflect=False, rounds=1)(toolkit)
    assert a.ok and a.parent == high.id and a.parent != low.id
    assert a.core_direction == "high"
    assert a.cost_usd == pytest.approx(0.25)
    assert len(toolkit.agent.specs) == 1
    assert f"Improve on attempt #{high.seq}" in toolkit.agent.specs[0].goal
    assert len(notes_of(run, a)) == 1


def test_refine_with_empty_history_starts_fresh(run, toolkit):
    a = AgentAttempt(mode="refine", reflect=False, rounds=1)(toolkit)
    assert a.ok and a.parent is None


def test_cross_reads_another_family(run, toolkit):
    other = make_attempt(run, value=0.4, direction="other family")
    prior = make_attempt(run, value=0.6, direction="best family")
    a = AgentAttempt(mode="cross", reflect=False, rounds=1)(toolkit)
    assert a.ok and a.parent == prior.id and a.core_direction == "best family"
    [(ref, text)] = toolkit.agent.reads
    assert text == "VALUE = 0.4\n"
    assert toolkit.agent.specs[0].readable == [ref]
    assert f"attempt #{other.seq}" in toolkit.agent.specs[0].goal
    assert not Path(ref).exists()


def test_failed_agent_result_holds_the_attempt_open(run, toolkit):
    toolkit = kit(run, ok=False)
    out = AgentAttempt(mode="fresh", rounds=1)(toolkit)
    assert out["reason"].startswith("agent: the CLI crashed") and out["cost_usd"] == pytest.approx(0.25)
    [ws] = run.open_workspaces()
    assert ws.label == out["held"] and ws.held == out["reason"]
    assert ws.state["meta"]["session_id"] == toolkit.agent.specs[0].session_id
    assert len(run.history) == 0


def test_held_attempt_records_the_backend_that_owns_its_session(run, monkeypatch):
    from groundhog import agents
    monkeypatch.setitem(agents.BACKENDS, "fake", (FakeAgent.__module__, "FakeAgent", "fake"))
    out = AgentAttempt(mode="fresh", rounds=1, model="m-1")(kit(run, ok=False))
    meta = run.workspace(out["held"]).state["meta"]
    assert meta["backend"] == "fake" and meta["model"] == "m-1"
    assert agents.backend_name(object()) is None


def test_agent_exception_holds_the_attempt_open(run, toolkit):
    toolkit = kit(run, error=RuntimeError("socket gone"))
    out = AgentAttempt(mode="fresh", rounds=1)(toolkit)
    assert "RuntimeError: socket gone" in out["reason"]
    assert len(run.open_workspaces()) == 1 and len(run.history) == 0


def test_on_failure_commit_commits_a_failed_attempt(run, toolkit):
    toolkit = kit(run, ok=False)
    a = AgentAttempt(mode="fresh", rounds=1, on_failure="commit")(toolkit)
    assert a.status == FAILED and a.failure.startswith("agent: the CLI crashed")
    assert run.store.for_attempt(a.id) == [] and run.open_workspaces() == []
    assert a.cost_usd == pytest.approx(0.25)


def test_held_attempt_closes_when_it_passes_the_gates(run, toolkit):
    from groundhog.core.run import GateError
    out = AgentAttempt(mode="fresh", rounds=1)(kit(run, ok=False))
    ws = run.workspace(out["held"])
    (ws.path / CORE_DIRECTION).unlink()
    with pytest.raises(GateError):
        ws.close()
    assert len(run.open_workspaces()) == 1
    (ws.path / CORE_DIRECTION).write_text("constant\n", encoding="utf-8")
    a = ws.close(name="closed by hand")
    assert a.status == DONE and a.name == "closed by hand" and a.cost_usd == pytest.approx(0.25)
    assert run.open_workspaces() == []


def test_resume_continues_the_held_session_then_commits(run, toolkit):
    toolkit = kit(run, ok=False)
    strategy = AgentAttempt(mode="fresh", rounds=1)
    out = strategy(toolkit)
    a = strategy.resume(toolkit, out["held"])
    first, again, reflect = toolkit.agent.specs
    assert again.resume and again.session_id == first.session_id and "stopped" in again.goal
    assert reflect.goal == REFLECT
    assert a.status == DONE and a.cost_usd == pytest.approx(0.75)
    assert len(notes_of(run, a)) == 3
    assert run.open_workspaces() == []


def test_loop_counts_held_attempts_cost(run, toolkit):
    lines = []
    made = loop(run, kit(run, ok=False), [(AgentAttempt(mode="fresh", rounds=1), 1)], n=2,
                out=lines.append)
    assert made == [] and len(run.open_workspaces()) == 2
    assert sum("held" in line for line in lines) == 2 and "$0.500" in lines[-1]


def test_loop_two_strategies_parallel(run, toolkit):
    lines = []
    strategies = [(AgentAttempt(mode="refine", reflect=False, rounds=1), 1), (AgentAttempt(mode="fresh", reflect=False, rounds=1), 1)]
    made = loop(run, toolkit, strategies, n=4, seed_strategy=AgentAttempt(mode="fresh", reflect=False, rounds=1),
                parallel=2, rng=random.Random(3), out=lines.append)
    assert len(made) == 5 and all(a.ok for a in made)
    assert len(run.history) == 5
    seed = min(made, key=lambda a: a.seq)
    assert seed.producer == "agent-fresh" and seed.parent is None
    assert {a.producer for a in made} == {"agent-fresh", "agent-refine"}
    assert all(a.parent for a in made if a.producer == "agent-refine")
    assert lines[-1].startswith("loop done: 5 attempts")
    assert run.open_workspaces() == []


def test_loop_stops_at_budget(run, toolkit):
    toolkit = kit(run, cost=1.0)
    made = loop(run, toolkit, [(AgentAttempt(mode="fresh", reflect=False, rounds=1), 1)], n=6, budget_usd=2.5,
                out=lambda s: None)
    assert len(made) == 3
    assert sum(a.cost_usd for a in made) == pytest.approx(3.0)


def test_loop_survives_a_crashing_strategy(run, toolkit):
    def crash(_toolkit):
        raise RuntimeError("nope")

    lines = []
    made = loop(run, toolkit, [(crash, 1)], n=2, out=lines.append)
    assert made == []
    assert sum("crashed: RuntimeError: nope" in line for line in lines) == 2


def test_rounds_resume_the_session_before_reflecting(run, toolkit):
    a = AgentAttempt(mode="fresh", rounds=3)(toolkit)
    assert a.ok
    work, *later = toolkit.agent.specs
    assert len(later) == 3 and all(s.resume and s.session_id == work.session_id for s in later)
    assert later[-1].goal == REFLECT and later[0].goal.startswith("Round 2 of 3")
    assert len(notes_of(run, a)) == 4
    assert a.cost_usd == pytest.approx(1.0)


def test_call_time_mode_override_names_the_producer(run, toolkit):
    a = AgentAttempt(mode="refine", reflect=False, rounds=1)(toolkit, {"mode": "fresh"})
    assert a.meta["mode"] == "fresh"
    assert a.producer == "agent-fresh"


def test_blind_exposure_hides_the_run(run, toolkit):
    make_attempt(run, value=0.6, direction="nearest neighbour")
    AgentAttempt(mode="fresh", reflect=False, rounds=1, exposure="blind")(toolkit)
    a = AgentAttempt(mode="refine", reflect=False, rounds=1, exposure="blind")(toolkit)
    fresh, refine = toolkit.agent.specs
    assert "nearest neighbour" not in fresh.goal and "Start a NEW approach" in fresh.goal
    assert "Improve on attempt #" in refine.goal
    for spec in (fresh, refine):
        assert "## Leaderboard" not in spec.goal and "## Learnings" not in spec.goal
        assert "Do not read other directories" in spec.goal
        assert {t.name for t in spec.tools} == {"eval", "note", "direction-change"}
    assert a.meta["exposure"] == "blind"


def test_full_exposure_shows_the_run(run, toolkit):
    make_attempt(run, value=0.6)
    AgentAttempt(mode="refine", reflect=False, rounds=1)(toolkit)
    [spec] = toolkit.agent.specs
    assert "## Leaderboard" in spec.goal and "## Learnings" in spec.goal
    assert {"attempts", "show", "learnings"} <= {t.name for t in spec.tools}


def test_unknown_exposure_is_refused(run, toolkit):
    out = AgentAttempt(mode="fresh", reflect=False, rounds=1, exposure="half")(toolkit)
    assert "unknown exposure" in out["reason"]


def test_cap_threads_keeps_a_value_already_set(monkeypatch):
    from groundhog.loop import cap_threads

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    cap_threads(8)
    assert os.environ["OMP_NUM_THREADS"] == "8" and os.environ["OPENBLAS_NUM_THREADS"] == "2"
