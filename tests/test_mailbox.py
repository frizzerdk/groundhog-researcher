import subprocess
import sys

import pytest

from groundhog.agents.mailbox import Mailbox
from groundhog.base.agent import AgentTool


def boom(_args):
    raise ValueError("tool broke")


@pytest.fixture
def box(tmp_path):
    calls = []
    tools = [AgentTool("echo", "echo the args", "echo <words...>", lambda args: "got " + " ".join(args)),
             AgentTool("boom", "always fails", "boom", boom)]
    with Mailbox(tmp_path / "mb", tools, timeout_s=20,
                 on_call=lambda tool, args, out, secs: calls.append((tool, args, out["ok"]))) as mb:
        mb.calls = calls
        yield mb


def call(box, *args):
    return subprocess.run([sys.executable, str(box.client), *args], capture_output=True, text=True,
                          encoding="utf-8", timeout=30)


def test_round_trip(box):
    r = call(box, "echo", "hello", "two words")
    assert r.returncode == 0, r.stderr
    assert r.stdout == "got hello two words\n"
    assert box.calls == [("echo", ["hello", "two words"], True)]
    assert list(box.box.glob("*.json")) == []


def test_unknown_tool_and_failing_tool_exit_nonzero(box):
    r = call(box, "nope")
    assert r.returncode == 1
    assert "unknown tool 'nope'" in r.stdout and "echo" in r.stdout
    r = call(box, "boom")
    assert r.returncode == 1
    assert "ValueError: tool broke" in r.stdout


def test_help_lists_only_spec_tools(box):
    r = call(box, "help")
    assert r.returncode == 0
    assert "python gh.py echo <words...>" in r.stdout
    assert "python gh.py boom" in r.stdout
    docs = box.docs()
    assert box.client.as_posix() in docs and "- echo <words...>: echo the args" in docs
