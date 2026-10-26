from groundhog.core.records import AttemptLog, LearningsStore, Ledger


def test_attempt_log_events_cost_and_listeners(tmp_path):
    seen = []

    def broken(_e):
        raise RuntimeError("listener errors never break logging")

    log = AttemptLog(tmp_path / "a" / "log.jsonl", listeners=[seen.append, broken])
    log.log("user", {"text": "go"})
    log.log("result", {"ok": True}, cost_usd=0.25)
    log.log("result", {"ok": True}, cost_usd=0.5, turn=2)
    assert [e["kind"] for e in log.events()] == ["user", "result", "result"]
    assert log.events()[2]["turn"] == 2
    assert "cost_usd" not in log.events()[0]
    assert log.total_cost() == 0.75
    assert len(seen) == 3


def test_attempt_log_skips_corrupt_lines(tmp_path):
    p = tmp_path / "log.jsonl"
    log = AttemptLog(p)
    log.log("a", cost_usd=1.0)
    with open(p, "a", encoding="utf-8") as f:
        f.write("{not json\n")
    log.log("b", cost_usd=2.0)
    assert [e["kind"] for e in log.events()] == ["a", "b"]
    assert log.total_cost() == 3.0


def test_ledger_numbering_and_helpers(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.tried("augment")
    ledger.saw("val up", measurements=["m1"])
    ledger.used(["m1", "m2"], "both")
    assert [(e["n"], e["kind"], e["measurements"]) for e in ledger.entries()] == [
        (1, "tried", []), (2, "saw", ["m1"]), (3, "used", ["m1", "m2"])]


def test_learnings_add_revise_retract_current_render(tmp_path):
    store = LearningsStore(tmp_path / "learn")
    assert store.current() == []
    assert store.render() == "(no learnings yet)"
    a = store.add("augmentation helps", cites=[{"attempt": "x", "n": 1}], tags=["aug"], by="me")
    b = store.add("k=1 beats k=3")
    c = store.add("to be retracted")
    store.revise(a, "small shifts help; rotations do not", cites=[{"attempt": "y", "n": 2}],
                 reason="new evidence")
    store.revise("Lnope", "ignored")
    store.retract(c, "wrong")

    cur = {item.id: item for item in store.current()}
    assert set(cur) == {a, b}
    assert cur[a].text == "small shifts help; rotations do not"
    assert [x["attempt"] for x in cur[a].cites] == ["x", "y"]
    assert cur[a].tags == ["aug"] and len(cur[a].history) == 2
    rendered = store.render()
    assert f"- [{a}] small shifts help" in rendered and "retracted" not in rendered
    assert store.render(limit=1) == f"- [{b}] k=1 beats k=3"
    assert LearningsStore(tmp_path / "learn").current()[0].id == a


def test_learnings_marks(tmp_path):
    store = LearningsStore(tmp_path)
    assert store.last_mark("condense") is None
    store.mark("condense", upto=3)
    store.add("x")
    store.mark("condense", upto=7)
    store.mark("other", upto=1)
    assert store.last_mark("condense")["upto"] == 7
    assert len(store.current()) == 1
