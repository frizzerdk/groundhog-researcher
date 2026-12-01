from pathlib import Path

import pytest

from groundhog.cli import main
from groundhog.core.run import CORE_DIRECTION


def ghg(task_file, run, *argv):
    main(["--task", str(task_file), "--run-dir", str(run.path), *argv])


def test_held_attempt_is_listed_and_closes_once_it_passes_the_gates(task_file, run, capsys):
    ws = run.start(producer="agent-fresh")
    (ws.path / "solution.py").write_text("VALUE = 0.7\n", encoding="utf-8")
    ws.hold("agent: timeout")
    ghg(task_file, run, "attempt", "open")
    assert "HELD: agent: timeout" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not closed: a fresh attempt must declare"):
        ghg(task_file, run, "attempt", "close", "--no-measure")
    (ws.path / CORE_DIRECTION).write_text("a constant\n", encoding="utf-8")
    ghg(task_file, run, "attempt", "close", "--no-measure", "--name", "kept the timed-out draft")
    assert "closed #1" in capsys.readouterr().out
    [a] = list(run.history)
    assert a.ok and a.name == "kept the timed-out draft"
    assert run.open_workspaces() == []


def test_init_writes_the_starter_and_keeps_an_existing_task(tmp_path, capsys):
    target = tmp_path / "starter"
    main(["init", str(target)])
    assert "groundhog loop 3" in capsys.readouterr().out
    source = (target / "task.py").read_text(encoding="utf-8")
    assert 'name="starter"' in source
    assert ".groundhog/" in (target / ".gitignore").read_text(encoding="utf-8").splitlines()
    compile(source, "task.py", "exec")
    with pytest.raises(SystemExit, match="exists; not overwritten"):
        main(["init", str(target)])


def test_starter_task_loads_and_scores_its_seed(tmp_path, capsys):
    np = pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    target = tmp_path / "starter"
    main(["init", str(target)])
    rng = np.random.RandomState(0)
    (target / "data").mkdir()
    for name, n in (("train", 50), ("val", 40), ("test", 40)):
        np.save(target / "data" / f"{name}.npy",
                np.column_stack([rng.randint(0, 256, (n, 784)), np.arange(n) % 10]).astype(np.uint8))
    capsys.readouterr()
    task = ["--task", str(target / "task.py")]
    main([*task, "stage", "val"])
    main([*task, "attempt", "new", "--producer", "test"])
    out = capsys.readouterr().out
    label = out.split("label ")[1].split()[0]
    workspace = out.split("path  ")[1].splitlines()[0].strip()
    (Path(workspace) / CORE_DIRECTION).write_text("predict the mean", encoding="utf-8")
    main([*task, "attempt", "commit", label, "--name", "the seed"])
    out = capsys.readouterr().out
    assert "committed #1" in out and "[done]" in out
    main([*task, "best"])
    assert "the seed" in capsys.readouterr().out


def test_backends_lists_every_backend_without_a_task_file(monkeypatch, capsys, tmp_path):
    from groundhog import agents
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("GROUNDHOG_BACKEND", raising=False)
    monkeypatch.delenv("GROUNDHOG_MODEL", raising=False)
    monkeypatch.setattr(agents.shutil, "which", lambda exe: "/bin/copilot" if exe == "copilot" else None)
    main(["backends"])
    out = capsys.readouterr().out
    assert "* copilot     installed | model auto" in out and "claude      not installed" in out
    assert "antigravity not installed (agy is not on PATH)" in out


def test_stage_refuses_a_test_split_without_a_traceback(task_file, run):
    with pytest.raises(SystemExit) as e:
        ghg(task_file, run, "stage", "test")
    assert "test split" in str(e.value.code)
    assert run.working_stage == "val"


def fake_backend(monkeypatch, made):
    from test_strategy import FakeAgent
    from groundhog import agents, cli

    def make_agent(name=None, model=None):
        made.append((name, model))
        return FakeAgent()
    monkeypatch.setattr(agents, "make_agent", make_agent)
    monkeypatch.setattr(cli, "_thinking_store", lambda run, args: None)


def test_resume_defaults_to_the_backend_that_started_the_session(task_file, run, monkeypatch, capsys):
    made = []
    fake_backend(monkeypatch, made)
    ws = run.start(producer="agent-fresh", meta={"mode": "fresh"})
    (ws.path / "solution.py").write_text("VALUE = 0.7\n", encoding="utf-8")
    (ws.path / CORE_DIRECTION).write_text("a constant\n", encoding="utf-8")
    ws.set_meta(session_id="s-1", backend="codex", model="gpt-x")
    ws.hold("agent: timeout")
    ghg(task_file, run, "attempt", "resume")
    assert made == [("codex", "gpt-x")]
    assert "committed #1" in capsys.readouterr().out


def test_resume_with_another_backend_drops_the_stored_model(task_file, run, monkeypatch):
    made = []
    fake_backend(monkeypatch, made)
    ws = run.start(producer="agent-fresh", meta={"mode": "fresh"})
    ws.set_meta(session_id="s-1", backend="codex", model="gpt-x")
    ws.hold("agent: timeout")
    ghg(task_file, run, "attempt", "resume", "--backend", "claude")
    assert made == [("claude", None)]


def test_loop_budget_caps_each_session(task_file, run, monkeypatch):
    from groundhog import agents
    made = []
    fake_backend(monkeypatch, made)
    agents_made = []
    real = agents.make_agent

    def keep(name=None, model=None):
        agents_made.append(real(name, model))
        return agents_made[-1]
    monkeypatch.setattr(agents, "make_agent", keep)
    ghg(task_file, run, "loop", "1", "--budget", "2.5")
    [agent] = agents_made
    assert agent.specs and all(s.budget_usd == 2.5 for s in agent.specs)


def test_guide_lists_the_topics_and_prints_one(capsys):
    main(["guide"])
    out = capsys.readouterr().out
    assert all(f"groundhog guide {t}" in out for t in ("setup", "iterate", "learnings", "loop", "sync"))
    main(["guide", "iterate"])
    assert "groundhog attempt commit" in capsys.readouterr().out


def test_learnings_jobs_from_the_command_line(task_file, run, tmp_path, capsys):
    ws = run.start(producer="manual")
    (ws.path / "solution.py").write_text("VALUE = 0.7\n", encoding="utf-8")
    (ws.path / CORE_DIRECTION).write_text("a constant\n", encoding="utf-8")
    ws.commit(name="a constant")
    ghg(task_file, run, "status")
    assert "groundhog guide learnings" in capsys.readouterr().out
    ghg(task_file, run, "learnings", "job")
    out = capsys.readouterr().out
    job = out.splitlines()[0].split()[1]
    assert job.startswith("link:") and "## The attempt" in out
    answer = tmp_path / "answer.json"
    answer.write_text("not json", encoding="utf-8")
    with pytest.raises(SystemExit, match="not applied"):
        ghg(task_file, run, "learnings", "answer", job, str(answer))
    answer.write_text('{"links": [{"idea": "new", "name": "constant value", "text": "a fixed VALUE", '
                      '"did": "set 0.7", "result": "val 0.7", "thought": "", "cites": []}]}', encoding="utf-16")
    ghg(task_file, run, "learnings", "answer", job, str(answer))
    assert "backlog 0 attempts to link, 1 ideas to conclude" in capsys.readouterr().out
    [idea] = run.learnings.nodes("idea")
    ghg(task_file, run, "learnings", idea.key)
    assert "constant value" in capsys.readouterr().out
    ghg(task_file, run, "learnings", "job")
    job = capsys.readouterr().out.splitlines()[0].split()[1]
    answer.write_text('{"learning": "One attempt, val 0.7 (#1).", "verdict": "open"}', encoding="utf-8")
    ghg(task_file, run, "learnings", "answer", job, str(answer))
    capsys.readouterr()
    ghg(task_file, run, "learnings", "job")
    assert capsys.readouterr().out.strip() == "no jobs"
    ghg(task_file, run, "learnings")
    assert "constant value" in capsys.readouterr().out


def test_eval_exits_with_1_when_a_stage_fails(task_file, run, tmp_path, capsys):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "solution.py").write_text("VALUE = (\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        ghg(task_file, run, "eval", str(broken))
    assert e.value.code == 1 and "FAILED" in capsys.readouterr().out
    good = tmp_path / "good"
    good.mkdir()
    (good / "solution.py").write_text("VALUE = 0.7\n", encoding="utf-8")
    ghg(task_file, run, "eval", str(good))
    assert "FAILED" not in capsys.readouterr().out
