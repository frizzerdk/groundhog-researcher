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
