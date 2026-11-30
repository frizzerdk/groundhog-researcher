import json
import re
import time

import pytest

from conftest import make_attempt
from groundhog.base.agent import LLM, LLMResult
from groundhog.base.learnings import GraphLearnings
from groundhog.core.learnings import EMPTY, IdeaGraph
from groundhog.core.util import file_lock
from groundhog.llms.tiers import Tiers
from groundhog.loop import loop


class FakeLLM(LLM):
    """Link: every attempt uses one idea (new the first time, known after). Conclude: echo the counts."""

    def __init__(self, cost=0.01, reply=None):
        self.cost = cost
        self.reply = reply
        self.prompts = []

    def complete(self, prompt, system=""):
        self.prompts.append(prompt)
        if self.reply is not None:
            return LLMResult(self.reply, cost_usd=self.cost)
        if "## Known ideas" in prompt:
            known = re.findall(r"^- (I-\w+) \|", prompt, re.M)
            mids = re.findall(r"^measurement (\S+)", prompt, re.M)
            seq = re.search(r"^attempt #(\d+)", prompt, re.M).group(1)
            link = {"did": f"set VALUE in #{seq}", "result": "val went up", "thought": "",
                    "cites": mids + ["m-made-up"]}
            link.update({"idea": known[0]} if known else
                        {"idea": "new", "name": "constant value", "text": "return a fixed VALUE"})
            return LLMResult(json.dumps({"links": [link]}), cost_usd=self.cost)
        links = len(re.findall(r"^- #\d+", prompt, re.M))
        return LLMResult(f'Sure: {{"learning": "pays across {links} attempts (#1)", "verdict": "pays"}}',
                         cost_usd=self.cost)


def store(run, llm=None, **kw):
    run.learnings = IdeaGraph(run, llm=Tiers(default=llm or FakeLLM()), **kw)
    return run.learnings


def test_tiers_fall_back_to_default_and_reject_unknown():
    default, cheap = FakeLLM(), FakeLLM()
    tiers = Tiers(default=default, cheap=cheap)
    assert tiers.get("cheap") is cheap and tiers.get("max") is default
    with pytest.raises(ValueError):
        tiers.get("huge")
    with pytest.raises(ValueError):
        Tiers(default=default, huge=cheap)


def test_empty_store_and_no_llm(run):
    assert isinstance(run.learnings, GraphLearnings)
    assert str(run.learnings.get()) == EMPTY
    make_attempt(run)
    assert run.learnings.update() == 0.0
    assert len(run.learnings.backlog()[0]) == 1


def test_link_then_conclude_builds_the_graph(run):
    llm = FakeLLM()
    s = store(run, llm)
    a = make_attempt(run, value=0.3)
    b = make_attempt(run, value=0.6, parent=a.id)
    assert s.backlog() == ([a.id, b.id], [])
    assert s.update() == pytest.approx(0.03)
    assert s.backlog() == ([], [])
    [idea] = s.nodes("idea")
    assert idea.fields["name"] == "constant value" and idea.fields["verdict"] == "pays"
    assert idea.fields["learning"] == "pays across 2 attempts (#1)"
    counts = idea.fields["counts"]
    assert counts["attempts"] == 2 and counts["best"] == f"0.6 (#{b.seq})"
    assert counts["vs parent"].startswith("1 of 1 better")
    assert {n.key for n in idea.neighbors("link")} == {a.id, b.id}
    assert [n.key for n in s.node(f"#{b.seq}").neighbors("link")] == [idea.key]
    [cite] = [e.fields["cites"] for e in s.edges(a.id)]
    assert cite == [m.id for m in run.store.for_attempt(a.id)]

    text = str(s.get())
    assert "[" + idea.key + "] constant value | 2 attempts, best 0.6 | pays:" in text
    assert "Evidence (2 links)" in str(s.get(idea.key))
    assert idea.key in s.search("constant").keys
    assert "constant value" in str(s.get(f"#{a.seq}"))


def test_new_link_makes_the_idea_stale_and_versions_append(run):
    s = store(run)
    a = make_attempt(run)
    s.update()
    [idea] = s.nodes("idea")
    make_attempt(run, parent=a.id)
    assert s.backlog()[1] == []
    s.update()
    assert "version 2" in str(s.get(idea.key))
    assert s.node(idea.key).fields["learning"] == "pays across 2 attempts (#1)"


def test_sealed_measurements_never_reach_link(run):
    llm = FakeLLM()
    s = store(run, llm)
    a = make_attempt(run)
    sealed = run.measure(a.id, stages=["test"], steering=False)[0].id
    s.update()
    assert all(sealed not in p for p in llm.prompts)
    assert all(sealed not in e.fields["cites"] for e in s.edges())


def test_anchors_belong_to_drivers(run):
    s = store(run)
    key = s.anchor("Small values", "VALUE above 1 breaks the scorer", by="frederik")
    with pytest.raises(ValueError):
        s.anchor("Small values", "again")
    with pytest.raises(PermissionError):
        s._write({"op": "idea", "key": key, "name": "overwrite"})
    assert "Anchors (set by the driver)" in str(s.get())
    s.add("seen it", about=key, by="agent")
    assert "seen it" in str(s.get(key))

    make_attempt(run)
    s.update()
    [idea] = [n for n in s.nodes("idea") if not n.fields["anchor"]]
    assert s.promote(idea.key) == idea.key
    assert s.node(idea.key).fields["anchor"]
    s.rebuild(full=True)
    assert {n.key for n in s.nodes("idea")} == {key, idea.key}


def test_rebuild_reconcludes_and_full_rebuild_relinks(run):
    llm = FakeLLM()
    s = store(run, llm)
    make_attempt(run)
    make_attempt(run)
    s.update()
    assert s.backlog() == ([], [])
    s.rebuild()
    assert s.backlog()[0] == [] and len(s.backlog()[1]) == 1
    s.update()
    s.rebuild(full=True)
    assert len(s.backlog()[0]) == 2 and s.nodes("idea") == []
    s.update()
    assert len(s.nodes("idea")) == 1
    assert len(list((run.root / "learnings").glob("derived-*.jsonl"))) == 2


def test_bad_replies_are_marked_not_retried(run):
    s = store(run, FakeLLM(reply="no json here"))
    make_attempt(run)
    assert s.update() == pytest.approx(0.01)
    assert s.backlog() == ([], [])
    assert str(s.get()) == EMPTY


def test_busy_lock_skips_update(run):
    s = store(run)
    make_attempt(run)
    with file_lock(run.root / "learnings" / "update.lock", timeout_s=0):
        assert s.update() == 0.0
    assert len(s.backlog()[0]) == 1


def test_loop_updates_learnings_and_counts_cost(run):
    from test_strategy import kit
    from groundhog.strategies.agent import AgentAttempt

    llm = FakeLLM(cost=0.5)
    s = store(run, llm, link_batch=1)
    toolkit = kit(run)
    made = loop(run, toolkit, [(AgentAttempt(mode="refine", reflect=False, rounds=1), 1)], 2,
                seed_strategy=AgentAttempt(mode="fresh", reflect=False, rounds=1), out=lambda _: None)
    assert len(made) == 3 and s.backlog() == ([], [])
    assert s.cost() == pytest.approx(0.5 * len(llm.prompts))
    assert "constant value" in toolkit.agent.specs[-1].goal
    assert "Ideas attempt" in toolkit.agent.specs[-1].goal


def test_a_slow_update_holds_no_attempt_slot(run):
    from test_strategy import kit
    from groundhog.strategies.agent import AgentAttempt

    s = store(run)
    update = s.update
    s.update = lambda: (time.sleep(1.5), update())[1]
    stamps = []
    made = loop(run, kit(run), [(AgentAttempt(mode="fresh", reflect=False, rounds=1), 1)], 4,
                out=lambda line: stamps.append(time.monotonic()) if line.startswith("[") else None)
    assert len(made) == 4 and s.backlog() == ([], [])
    assert stamps[-1] - stamps[0] < 3.0


def test_learn_every_defers_the_update(run):
    from test_strategy import kit
    from groundhog.strategies.agent import AgentAttempt

    s = store(run)
    update = s.update
    events = []
    s.update = lambda: (events.append("update"), update())[1]
    loop(run, kit(run), [(AgentAttempt(mode="fresh", reflect=False, rounds=1), 1)], 3, learn_every=10,
         out=lambda line: events.append("attempt") if line.startswith("[") else None)
    assert events[:3] == ["attempt"] * 3 and set(events[3:]) == {"update"}
    assert s.backlog() == ([], [])


def test_jobs_let_a_caller_do_the_thinking_without_an_llm(run):
    s, llm = run.learnings, FakeLLM()
    assert s.job() is None
    a = make_attempt(run, value=0.3)
    job, text = s.job()
    assert job == f"link:{a.id}" and "## Known ideas" in text and "Reply with JSON only" in text
    with pytest.raises(ValueError):
        s.answer(job, "I think it used a constant.")
    with pytest.raises(KeyError):
        s.answer("link:nothing", "{}")
    assert s.backlog() == ([a.id], [])
    s.answer(job, llm.complete(text).text)
    job, text = s.job()
    assert job.startswith("conclude:I-") and "## All links to this idea" in text
    s.answer(job, llm.complete(text).text)
    assert s.job() is None and s.backlog() == ([], []) and s.cost() == 0.0
    [idea] = s.nodes("idea")
    assert idea.fields["verdict"] == "pays" and idea.fields["learning"] == "pays across 1 attempts (#1)"
