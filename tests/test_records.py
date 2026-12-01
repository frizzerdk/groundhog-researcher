from groundhog.core.records import AttemptLog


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
