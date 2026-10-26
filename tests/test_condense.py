import json
import random

from conftest import make_attempt
from groundhog.base.agent import LLM, LLMResult
from groundhog.base.history import FAILED
from groundhog.core.run import CORE_DIRECTION
from groundhog.loop import loop
from groundhog.strategies.condense import MARK, Condense


class FakeLLM(LLM):
    def __init__(self, reply="", cost=0.01, error=""):
        self.reply = reply
        self.cost = cost
        self.error = error
        self.prompts = []

    def complete(self, prompt, system=""):
        self.prompts.append(prompt)
        text = self.reply(self) if callable(self.reply) else self.reply
        return LLMResult(text, cost_usd=self.cost, error=self.error)


def attempts_with_ledgers(run, values):
    out = []
    for v in values:
        ws = run.start(producer="test")
        (ws.path / "solution.py").write_text(f"VALUE = {v}\n", encoding="utf-8")
        (ws.path / CORE_DIRECTION).write_text("use a constant\n", encoding="utf-8")
        ws.ledger.tried(f"set VALUE to {v}")
        ws.ledger.saw(f"val went to {v}")
        out.append(ws.commit())
    return out


def test_condense_adds_learnings_with_cites_and_marks_progress(run):
    made = attempts_with_ledgers(run, [0.2, 0.4, 0.6])
    reply = json.dumps({"add": [{"text": "Larger VALUE scores higher.",
                                 "cites": [{"attempt": made[2].short, "entry": 2}]}]})
    llm = FakeLLM("Here you go:\n" + reply)
    out = Condense()(run.toolkit(llm=llm))
    assert out["applied"] == {"add": 1, "revise": 0, "retract": 0}
    [l] = run.learnings.current()
    assert l.text == "Larger VALUE scores higher." and l.by == "condense"
    assert l.cites == [{"attempt": "#3", "entry": 2}]
    prompt = llm.prompts[0]
    assert "set VALUE to 0.4" in prompt and "score 0.6" in prompt
    assert run.learnings.last_mark(MARK)["through"] == made[-1].seq


def test_condense_waits_for_enough_new_attempts(run):
    attempts_with_ledgers(run, [0.2, 0.4, 0.6])
    llm = FakeLLM(json.dumps({}))
    Condense()(run.toolkit(llm=llm))
    attempts_with_ledgers(run, [0.7])
    assert Condense()(run.toolkit(llm=llm)) is None
    assert len(llm.prompts) == 1
    attempts_with_ledgers(run, [0.8, 0.9])
    Condense()(run.toolkit(llm=llm))
    assert len(llm.prompts) == 2
    assert "set VALUE to 0.7" in llm.prompts[1] and "set VALUE to 0.2" not in llm.prompts[1]


def test_condense_revises_and_retracts_known_ids_only(run):
    keep = run.learnings.add("VALUE above 0.5 helps.")
    drop = run.learnings.add("VALUE does not matter.")
    attempts_with_ledgers(run, [0.2, 0.4, 0.6])
    reply = json.dumps({"revise": [{"id": keep, "text": "VALUE 0.6 scores 0.6.", "reason": "number"},
                                   {"id": "Lmissing", "text": "x"}],
                        "retract": [{"id": drop, "reason": "contradicted by #3"}]})
    out = Condense()(run.toolkit(llm=FakeLLM(reply)))
    assert out["applied"] == {"add": 0, "revise": 1, "retract": 1}
    assert [l.text for l in run.learnings.current()] == ["VALUE 0.6 scores 0.6."]


def test_condense_bad_reply_changes_nothing_but_moves_the_mark(run):
    attempts_with_ledgers(run, [0.2, 0.4, 0.6])
    out = Condense()(run.toolkit(llm=FakeLLM("no json here")))
    assert out["applied"] == {} and run.learnings.current() == []
    assert run.learnings.last_mark(MARK)["error"] == "unparsed reply"


def test_condense_without_llm_does_nothing(run):
    attempts_with_ledgers(run, [0.2, 0.4, 0.6])
    assert Condense()(run.toolkit()) is None


def test_loop_counts_condense_cost(run):
    attempts_with_ledgers(run, [0.2, 0.4, 0.6])
    lines = []
    loop(run, run.toolkit(llm=FakeLLM("{}", cost=0.5)), [(Condense(), 1)], 1,
         rng=random.Random(0), out=lines.append)
    assert "$0.500" in lines[-1]


def test_condense_sees_failed_attempts(run):
    make_attempt(run, 0.3)
    ws = run.start(producer="test")
    (ws.path / "solution.py").write_text("FAIL_VAL = True\nVALUE = 1\n", encoding="utf-8")
    (ws.path / CORE_DIRECTION).write_text("use a constant\n", encoding="utf-8")
    ws.ledger.tried("set FAIL_VAL")
    ws.commit(status=FAILED, failure="val refused")
    make_attempt(run, 0.5)
    llm = FakeLLM("{}")
    Condense()(run.toolkit(llm=llm))
    assert "failure: val refused" in llm.prompts[0] and "set FAIL_VAL" in llm.prompts[0]


def test_loop_runs_between_strategies_after_attempts_without_taking_slots(run):
    attempts_with_ledgers(run, [0.2, 0.4])
    llm = FakeLLM("{}", cost=0.5)

    def attempt(toolkit):
        return make_attempt(run, 0.3)

    made = loop(run, run.toolkit(llm=llm), [(attempt, 1)], 3, between=[Condense()],
                rng=random.Random(0), out=lambda _: None)
    assert len(made) == 3
    assert [m["through"] for m in run.learnings.events() if m["op"] == "mark"] == [3]
    assert len(llm.prompts) == 1
