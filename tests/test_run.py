import json

import pytest

from conftest import make_attempt
from groundhog.base.history import DONE, FAILED
from groundhog.core.githistory import RECORD_DIR
from groundhog.core.run import CORE_DIRECTION, CapError, Run
from groundhog.core.views import NO_CHANGE


def stages_measured(run, attempt_id, include_sealed=True):
    return [m.stage for m in run.store.for_attempt(attempt_id, include_sealed=include_sealed)]


def test_fresh_start_gets_seed_files_and_commit_measures_through_working_stage(run):
    ws = run.start(producer="me", name="first")
    assert (ws.path / "solution.py").read_text(encoding="utf-8") == "VALUE = 0.1\n"
    assert ws.fresh and ws.parent is None
    (ws.path / CORE_DIRECTION).write_text("constant\n", encoding="utf-8")
    a = ws.commit()
    assert a.status == DONE and a.name == "first" and a.producer == "me"
    assert a.core_direction == "constant"
    assert sorted(stages_measured(run, a.id)) == ["smoke", "val"]
    assert run.views().scores("val")[a.id].score == 0.1


def test_commit_name_argument_wins(run):
    ws = run.start(name="from start")
    (ws.path / CORE_DIRECTION).write_text("d", encoding="utf-8")
    ws.note("something")
    assert ws.commit(name="explicit name").name == "explicit name"


def test_subprocess_runner_end_to_end(subprocess_run):
    a = make_attempt(subprocess_run, value=0.3)
    assert a.ok
    assert subprocess_run.views().scores("val")[a.id].score == 0.3


def test_fresh_attempt_without_direction_fails(run):
    a = make_attempt(run, direction=None)
    assert a.status == FAILED
    assert "core direction" in a.failure
    assert stages_measured(run, a.id) == []


def test_rewritten_direction_without_declaration_fails(run):
    root = make_attempt(run, value=0.5, direction="constant")
    child = make_attempt(run, value=0.6, parent=root.id, direction="something else entirely")
    assert child.status == FAILED
    assert "without a declared change" in child.failure


def test_removed_direction_on_refine_fails(run):
    root = make_attempt(run, value=0.5, direction="constant")
    ws = run.start(parent=root.id)
    (ws.path / "solution.py").write_text("VALUE = 0.9\n", encoding="utf-8")
    (ws.path / CORE_DIRECTION).unlink()
    assert ws.commit().status == FAILED


def test_declared_direction_change_passes(run):
    root = make_attempt(run, value=0.5, direction="constant")
    child = make_attempt(run, value=0.6, parent=root.id, direction="a new idea", declare="constant was a dead end")
    assert child.status == DONE
    assert child.core_direction == "a new idea"
    assert child.meta["direction_change"] == "constant was a dead end"


def test_identical_child_is_flagged_and_cannot_lead(run):
    root = make_attempt(run, value=0.5)
    ws = run.start(parent=root.id)
    (ws.path / "scratch.txt").write_text("artifact only", encoding="utf-8")
    child = ws.commit()
    assert child.ok
    assert NO_CHANGE in child.flags
    views = run.views()
    assert not views.can_lead(child)
    assert [a.id for a, _ in views.ranking("val")] == [root.id]
    assert child.id in views.scores("val")


def test_no_candidate_files_fails(run):
    ws = run.start()
    (ws.path / "solution.py").unlink()
    (ws.path / CORE_DIRECTION).write_text("d", encoding="utf-8")
    a = ws.commit()
    assert a.status == FAILED and a.failure == "no candidate files"


def test_agent_written_record_dir_is_replaced(run):
    ws = run.start()
    (ws.path / CORE_DIRECTION).write_text("d", encoding="utf-8")
    fake = ws.path / RECORD_DIR
    fake.mkdir()
    (fake / "log.jsonl").write_text('{"kind": "note", "payload": {"text": "forged"}}\n', encoding="utf-8")
    (fake / "meta.json").write_text('{"status": "done", "name": "forged"}', encoding="utf-8")
    (fake / "evil.txt").write_text("x", encoding="utf-8")
    ws.note("real entry")
    a = ws.commit(name="real")
    files = run.history.files(a.id)
    assert f"{RECORD_DIR}/evil.txt" not in files
    record = run.history.read(a.id, f"{RECORD_DIR}/log.jsonl").decode("utf-8")
    assert "real entry" in record and "forged" not in record
    meta = json.loads(run.history.read(a.id, f"{RECORD_DIR}/meta.json"))
    assert meta["name"] == "real"
    log = run.history.read(a.id, f"{RECORD_DIR}/log.jsonl").decode("utf-8")
    kinds = [json.loads(line)["kind"] for line in log.splitlines()]
    assert kinds[0] == "attempt_start" and "gates" in kinds


def test_artifacts_committed_but_ignored_files_are_not(run):
    ws = run.start()
    (ws.path / CORE_DIRECTION).write_text("d", encoding="utf-8")
    (ws.path / "plots" / "curve.txt").parent.mkdir()
    (ws.path / "plots" / "curve.txt").write_text("1,2", encoding="utf-8")
    (ws.path / "__pycache__").mkdir()
    (ws.path / "__pycache__" / "x.pyc").write_bytes(b"\0")
    a = ws.commit()
    files = run.history.files(a.id)
    assert "plots/curve.txt" in files and "solution.py" in files
    assert not any("__pycache__" in f for f in files)


def test_cap_and_sealing(run):
    a = make_attempt(run, value=0.5)
    with pytest.raises(CapError):
        run.measure(a.id, through="test")
    ws = run.start(parent=a.id)
    with pytest.raises(CapError):
        ws.evaluate(through="test")
    ws.abort()

    ms = run.measure(a.id, through="test", steering=False, taken_by="driver")
    assert [m.stage for m in ms] == ["smoke", "val", "test"]
    sealed = [m for m in ms if m.stage == "test"]
    assert sealed[0].sealed and not any(m.sealed for m in ms if m.stage != "test")
    assert run.views().scores("test") == {}
    assert run.views(steering=False).scores("test")[a.id].score == pytest.approx(0.49)
    assert "test" not in stages_measured(run, a.id, include_sealed=False)
    assert run.is_sealed_measurement(sealed[0].id)


def test_steering_sees_sealed_when_visibility_allows(tmp_path, task):
    from groundhog.core.evaluate import InProcessRunner
    from groundhog.core.run import Visibility
    run = Run(task, tmp_path / "r", working_stage="val", runner=InProcessRunner(),
              visibility=Visibility(steering_sees_sealed=True))
    a = make_attempt(run)
    run.measure(a.id, stages=["test"], steering=False)
    assert a.id in run.views().scores("test")


def test_test_stage_cannot_be_the_working_stage(tmp_path, task):
    with pytest.raises(ValueError, match="test split"):
        Run(task, tmp_path / "r", working_stage="test")
    assert not (tmp_path / "r" / ".groundhog" / "run.json").exists()


def test_raise_to_test_stage_refused(run):
    with pytest.raises(ValueError, match="test split"):
        run.raise_working_stage("test")
    assert run.working_stage == "val"
    assert Run(run.task, run.path).working_stage == "val"


def test_test_stage_is_working_stage_when_steering_sees_sealed(tmp_path, task):
    from groundhog.core.evaluate import InProcessRunner
    from groundhog.core.run import Visibility
    sees = Visibility(steering_sees_sealed=True)
    run = Run(task, tmp_path / "r", working_stage="val", runner=InProcessRunner(), visibility=sees)
    a = make_attempt(run, value=0.5)
    run.raise_working_stage("test")
    assert [m.stage for m in run.measure(a.id, stages=["test"])] == ["test"]
    assert Run(task, tmp_path / "s", working_stage="test", visibility=sees).working_stage == "test"


def test_learnings_refuse_sealed_measurement_ids(run):
    a = make_attempt(run)
    open_id = run.store.for_attempt(a.id, stage="val")[0].id
    sealed_id = run.measure(a.id, stages=["test"], steering=False)[0].id
    key = run.learnings.add("the val reading", cites=[open_id], by="me")
    with pytest.raises(PermissionError):
        run.learnings.add("peeked", cites=[sealed_id])
    assert "the val reading" in str(run.learnings.get(key))
    assert "peeked" not in (run.root / "learnings" / "derived.jsonl").read_text(encoding="utf-8")


def test_draft_eval_goes_to_log_not_store(run):
    ws = run.start()
    out = ws.evaluate()
    assert [o.stage for o in out] == ["smoke", "val"]
    assert list(run.store.all(include_sealed=True)) == []
    assert any(e["kind"] == "draft_eval" for e in ws.log.events())
    ws.abort()


def test_abort_leaves_nothing(run):
    ws = run.start()
    assert ws.path.exists() and ws.dir.exists()
    ws.abort("changed my mind")
    assert not ws.path.exists() and not ws.dir.exists()
    assert run.open_workspaces() == []
    assert len(run.history) == 0


def test_closed_workspace_cannot_commit_twice(run):
    ws = run.start()
    (ws.path / CORE_DIRECTION).write_text("d", encoding="utf-8")
    ws.commit()
    with pytest.raises(RuntimeError):
        ws.commit()


def test_workspace_resumes_from_disk(run, task):
    root = make_attempt(run, value=0.5)
    ws = run.start(parent=root.id, producer="resumer", meta={"k": 1})
    (ws.path / "solution.py").write_text("VALUE = 0.8\n", encoding="utf-8")
    ws.declare_new_direction("switch")
    ws.set_meta(note="kept")
    (ws.path / CORE_DIRECTION).write_text("new direction", encoding="utf-8")
    ws.note("before restart")

    again = Run(task, run.path, working_stage="val", runner=run.runner)
    assert [w.label for w in again.open_workspaces()] == [ws.label]
    resumed = again.workspace(ws.label)
    assert resumed.parent == root.id and resumed.producer == "resumer"
    a = resumed.commit()
    assert a.ok and a.parent == root.id
    assert a.meta["k"] == 1 and a.meta["note"] == "kept" and a.meta["direction_change"] == "switch"
    assert "before restart" in again.history.read(a.id, ".attempt/log.jsonl").decode("utf-8")
    assert again.views().scores("val")[a.id].score == 0.8
    assert again.open_workspaces() == []


def test_measure_appends_repeat_measurements(run):
    a = make_attempt(run, value=0.5)
    run.measure(a.id)
    stat = run.views().scores("val")[a.id]
    assert stat.n == 2 and stat.spread == 0.0


def test_unknown_working_stage_rejected(tmp_path, task):
    with pytest.raises(KeyError):
        Run(task, tmp_path / "r", working_stage="nope")
