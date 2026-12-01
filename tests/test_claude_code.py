import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

import pytest

from groundhog.agents import claude_code
from groundhog.agents.claude_code import ClaudeCode, normalize, rule_path
from groundhog.base.agent import AgentSpec, AgentTool
from groundhog.base.sandbox import Sandbox, SandboxProcess


def test_normalize_system_init():
    [ev] = normalize({"type": "system", "subtype": "init", "model": "haiku", "session_id": "s1",
                      "tools": ["Bash"]})
    assert ev.kind == "start" and ev.payload == {"model": "haiku", "session_id": "s1", "tools": ["Bash"]}
    assert normalize({"type": "system", "subtype": "other"}) == []
    assert normalize({"type": "unknown"}) == []


def test_normalize_assistant_blocks():
    raw = {"type": "assistant", "message": {"content": [
        {"type": "thinking", "thinking": "hmm"},
        {"type": "text", "text": "I will edit"},
        {"type": "tool_use", "id": "t1", "name": "Edit", "input": {"file_path": "solution.py"}},
    ]}}
    evs = normalize(raw)
    assert [e.kind for e in evs] == ["thinking", "text", "tool_call"]
    assert evs[0].payload == {"text": "hmm"}
    assert evs[2].payload == {"id": "t1", "name": "Edit", "input": {"file_path": "solution.py"}}
    assert evs[1].raw is raw
    assert normalize({"type": "assistant", "message": {"content": None}}) == []


def test_normalize_tool_results():
    raw = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": True,
         "content": [{"type": "text", "text": "line a"}, {"type": "text", "text": "line b"}, "junk"]},
        {"type": "tool_result", "tool_use_id": "t2", "content": "plain"},
    ]}}
    a, b = normalize(raw)
    assert a.kind == "tool_result" and a.payload == {"id": "t1", "error": True, "text": "line a\nline b"}
    assert b.payload == {"id": "t2", "error": False, "text": "plain"}
    assert normalize({"type": "user", "message": {"content": "a plain prompt"}}) == []


def test_normalize_result_cost():
    [ev] = normalize({"type": "result", "subtype": "success", "is_error": False, "result": "done",
                      "num_turns": 4, "total_cost_usd": 0.0123, "usage": {"input_tokens": 9}})
    assert ev.kind == "result" and ev.cost_usd == 0.0123
    assert ev.payload == {"ok": True, "text": "done", "turns": 4, "usage": {"input_tokens": 9}}
    [bad] = normalize({"type": "result", "subtype": "error_max_turns", "total_cost_usd": None})
    assert bad.payload["ok"] is False and bad.cost_usd == 0.0


class FakeWindowsPath(PureWindowsPath):
    def resolve(self):
        return self


class FakePosixPath(PurePosixPath):
    def resolve(self):
        return self


def test_rule_path_windows_style(monkeypatch):
    monkeypatch.setattr(claude_code, "Path", FakeWindowsPath)
    assert rule_path(r"C:\Users\Me\run\ref") == "//c/Users/Me/run/ref"


def test_rule_path_posix_style(monkeypatch):
    monkeypatch.setattr(claude_code, "Path", FakePosixPath)
    assert rule_path("/home/me/run/ref") == "//home/me/run/ref"


class FakeSandbox(Sandbox):
    def __init__(self, enforced=False, lines=(), rc=0):
        self.enforced = enforced
        self.lines = lines
        self.rc = rc
        self.specs = []

    def start(self, spec):
        self.specs.append(spec)
        if "--append-system-prompt-file" in spec.cmd:
            self.system = Path(spec.cmd[spec.cmd.index("--append-system-prompt-file") + 1]).read_text(encoding="utf-8")
        sandbox = self

        class Proc(SandboxProcess):
            stdout = io.StringIO("".join(line + "\n" for line in sandbox.lines))

            def wait(self):
                return sandbox.rc

            def kill(self):
                pass

            def stderr_text(self):
                return "boom on stderr"

        return Proc()


def spec(tmp_path, **kw):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return AgentSpec(goal="do it", workspace=ws, **kw)


def test_command_unenforced_uses_restricted_dontask_and_deny_rules(tmp_path):
    r1, r2 = tmp_path / "ref1", tmp_path / "ref2"
    r1.mkdir()
    r2.mkdir()
    cc = ClaudeCode(exe="claude-not-installed-xyz", sandbox=FakeSandbox(enforced=False), effort="low")
    cmd = cc.command(spec(tmp_path, readable=[r1, r2], session_id="sid", budget_usd=0.5), "SYS")
    assert cmd[0] == "claude-not-installed-xyz" and cmd[1] == "-p"
    assert "--restricted" in cmd
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert "bypassPermissions" not in cmd
    deny = cmd[cmd.index("--disallowedTools") + 1].split(",")
    assert deny == [f"Edit({rule_path(r1)}/**)", f"Write({rule_path(r1)}/**)",
                    f"Edit({rule_path(r2)}/**)", f"Write({rule_path(r2)}/**)"]
    assert cmd.count("--add-dir") == 2
    assert cmd[cmd.index("--append-system-prompt-file") + 1] == "SYS"
    assert cmd[cmd.index("--effort") + 1] == "low"
    assert cmd[cmd.index("--max-budget-usd") + 1] == "0.5"
    assert cmd[cmd.index("--session-id") + 1] == "sid" and "--resume" not in cmd


def test_command_enforced_and_resume(tmp_path):
    cc = ClaudeCode(exe="claude-not-installed-xyz", sandbox=FakeSandbox(enforced=True))
    cmd = cc.command(spec(tmp_path, session_id="sid", resume=True, model="opus"), "SYS")
    assert cmd[cmd.index("--permission-mode") + 1] == "bypassPermissions"
    assert "--restricted" not in cmd and "--disallowedTools" not in cmd
    assert cmd[cmd.index("--resume") + 1] == "sid" and "--session-id" not in cmd
    assert cmd[cmd.index("--model") + 1] == "opus"
    assert "--add-dir" not in cmd


def test_command_unenforced_without_readable_has_no_deny(tmp_path):
    cmd = ClaudeCode(exe="claude-not-installed-xyz", sandbox=FakeSandbox()).command(spec(tmp_path), "SYS")
    assert "--disallowedTools" not in cmd and "--session-id" not in cmd


STREAM = [
    json.dumps({"type": "system", "subtype": "init", "session_id": "abc", "model": "haiku"}),
    "not json at all",
    json.dumps({"type": "assistant", "session_id": "abc",
                "message": {"content": [{"type": "text", "text": "hi"}]}}),
    json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "all done",
                "session_id": "abc", "num_turns": 3, "total_cost_usd": 0.02, "usage": {"x": 1}}),
]


def test_run_parses_stream_and_passes_goal_and_tool_docs(tmp_path):
    sandbox = FakeSandbox(lines=STREAM)
    events = []
    tool = AgentTool("eval", "evaluate", "eval [stage]", lambda a: "ok")
    res = ClaudeCode(exe="claude-not-installed-xyz", sandbox=sandbox).run(spec(tmp_path, tools=[tool], on_event=events.append))
    assert res.ok and res.text == "all done" and res.session_id == "abc"
    assert res.cost_usd == 0.02 and res.turns == 3 and res.usage == {"x": 1}
    assert [e.kind for e in events] == ["start", "text", "text", "result"]
    assert events[1].payload == {"text": "not json at all"}
    sb = sandbox.specs[0]
    assert sb.stdin == "do it"
    system = sandbox.system
    assert "eval [stage]: evaluate" in system and "gh.py" in system


@pytest.mark.parametrize("lines,expect", [
    ((), "exit 1"),
    ((json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True}),),
     "error_during_execution"),
    ((json.dumps({"type": "result", "subtype": "success", "is_error": True,
                  "result": "Failed to authenticate: OAuth session expired"}),),
     "Failed to authenticate"),
])
def test_run_failures(tmp_path, lines, expect):
    res = ClaudeCode(exe="claude-not-installed-xyz", sandbox=FakeSandbox(lines=lines, rc=1)).run(spec(tmp_path, session_id="s0"))
    assert not res.ok
    assert expect in res.error
    assert res.session_id == "s0"
