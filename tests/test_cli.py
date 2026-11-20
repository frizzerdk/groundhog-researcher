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


def test_init_writes_a_task_that_loads_and_scores_its_seed(tmp_path, capsys):
    target = tmp_path / "starter"
    main(["init", str(target)])
    assert "groundhog loop 3" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="exists; not overwritten"):
        main(["init", str(target)])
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
