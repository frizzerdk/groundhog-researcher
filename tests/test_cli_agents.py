"""The Copilot, Codex, Antigravity and OpenCode backends: commands, event streams, one fake run.

The event lines are copied from real runs of the CLIs.
"""

import io
import json

import pytest

from groundhog import agents
from groundhog.agents.antigravity import Antigravity
from groundhog.agents.cli_agent import AgentLLM, RunState
from groundhog.agents.codex import Codex
from groundhog.agents.copilot import Copilot
from groundhog.agents.opencode import OpenCode
from groundhog.base.agent import AgentSpec, AgentTool
from groundhog.base.sandbox import Sandbox, SandboxProcess

COPILOT = [
    {"type": "session.start", "data": {"sessionId": "cop-1", "version": 1}},
    {"type": "assistant.message", "data": {"content": "", "toolRequests": [
        {"toolCallId": "c1", "name": "powershell", "arguments": {"command": "echo hi"}}]}},
    {"type": "tool.execution_complete", "data": {"toolCallId": "c1", "success": True,
                                                  "result": {"content": "hi\n"}}},
    {"type": "assistant.message_delta", "data": {"deltaContent": "DO"}},
    {"type": "assistant.message", "data": {"content": "DONE", "toolRequests": []}},
    {"type": "result", "sessionId": "cop-1", "exitCode": 0, "usage": {"premiumRequests": 2}},
]

CODEX = [
    {"type": "thread.started", "thread_id": "cdx-1"},
    {"type": "turn.started"},
    {"type": "item.started", "item": {"id": "item_0", "type": "command_execution", "command": "echo hi",
                                      "aggregated_output": "", "exit_code": None, "status": "in_progress"}},
    {"type": "item.completed", "item": {"id": "item_0", "type": "command_execution", "command": "echo hi",
                                        "aggregated_output": "hi\r\n", "exit_code": 0, "status": "completed"}},
    {"type": "item.completed", "item": {"id": "item_1", "type": "agent_message", "text": "DONE"}},
    {"type": "turn.completed", "usage": {"input_tokens": 100, "output_tokens": 5}},
]

CODEX_FAILED = [
    {"type": "thread.started", "thread_id": "cdx-2"},
    {"type": "turn.started"},
    {"type": "error", "message": "model not supported"},
    {"type": "turn.failed", "error": {"message": "model not supported"}},
]

OPENCODE = [
    {"type": "step_start", "sessionID": "ses_1", "part": {"type": "step-start"}},
    {"type": "tool_use", "sessionID": "ses_1", "part": {"type": "tool", "tool": "bash", "callID": "call-1", "state": {
        "status": "completed", "input": {"command": "echo hi"}, "output": "hi\n"}}},
    {"type": "step_finish", "sessionID": "ses_1", "part": {"type": "step-finish", "reason": "tool-calls", "cost": 0.01,
                                                           "tokens": {"input": 10, "output": 2, "reasoning": 0}}},
    {"type": "text", "sessionID": "ses_1", "part": {"type": "text", "text": "DONE"}},
    {"type": "step_finish", "sessionID": "ses_1", "part": {"type": "step-finish", "reason": "stop", "cost": 0.02,
                                                           "tokens": {"input": 12, "output": 1, "reasoning": 0}}},
]

AGY = [
    {"event": "init", "conversation_id": "agy-1", "init": {"model": "gemini-3.8-flash-low", "tools": []}},
    {"event": "step_update", "step_update": {"conversation_id": "agy-1", "step_index": 0, "state": "DONE",
                                             "step_type": "user_input"}},
    {"event": "step_update", "step_update": {
        "conversation_id": "agy-1", "step_index": 1, "state": "ACTIVE", "step_type": "tool",
        "tool_name": "run_command", "tool_info": {"name": "run_command", "parameters": {"CommandLine": "echo hi"}}}},
    {"event": "step_update", "step_update": {
        "conversation_id": "agy-1", "step_index": 1, "state": "DONE", "step_type": "tool", "tool_name": "run_command",
        "duration_seconds": 0.66, "tool_info": {"name": "run_command", "parameters": {"CommandLine": "echo hi"},
                                                "output": "Command exited with code 0.\n\nCommand output:\nhi\r\n"}}},
    {"event": "step_update", "step_update": {"conversation_id": "agy-1", "step_index": 2, "state": "ACTIVE",
                                             "step_type": "agent_response", "text_delta": "DO"}},
    {"event": "step_update", "step_update": {"conversation_id": "agy-1", "step_index": 2, "state": "DONE",
                                             "step_type": "agent_response", "text_delta": "NE\n",
                                             "usage": {"input_tokens": 12877, "output_tokens": 2}}},
    {"event": "result", "result": {"conversation_id": "agy-1", "status": "SUCCESS", "response": "DONE\n",
                                   "num_turns": 1, "usage": {"input_tokens": 12877, "output_tokens": 2}}},
]


class FakeSandbox(Sandbox):
    def __init__(self, lines=(), rc=0, enforced=False):
        self.enforced = enforced
        self.lines = [json.dumps(x) if isinstance(x, dict) else x for x in lines]
        self.rc = rc
        self.specs = []

    def start(self, spec):
        self.specs.append(spec)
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


def kinds(backend, lines):
    state = RunState()
    return [e.kind for raw in lines for e in backend.events(raw, state)], state


@pytest.mark.parametrize("cls,lines,session,turns", [
    (Copilot, COPILOT, "cop-1", 2), (Codex, CODEX, "cdx-1", 1),
    (OpenCode, OPENCODE, "ses_1", 2), (Antigravity, AGY, "agy-1", 1)])
def test_event_stream_gives_the_session_the_last_text_and_a_result(cls, lines, session, turns):
    seen, state = kinds(cls(), lines)
    assert seen[0] == "start" and seen[-1] == "result"
    assert "tool_call" in seen and "tool_result" in seen and "text" in seen
    assert state.done and not state.error
    assert (state.session_id, state.text, state.turns) == (session, "DONE", turns)


def test_copilot_cost_is_the_runs_share_of_the_sessions_ai_credits():
    cop = Copilot(usd_per_credit=0.01)
    lines = COPILOT[:-1] + [{"type": "session.usage_checkpoint", "data": {"totalNanoAiu": 227036500}}, COPILOT[-1]]
    _, first = kinds(cop, lines)
    assert first.cost_usd == pytest.approx(0.00227036500) and first.usage["ai_credits"] == pytest.approx(0.2270365)
    lines[-2] = {"type": "session.usage_checkpoint", "data": {"totalNanoAiu": 245324000}}
    _, second = kinds(cop, lines)
    assert second.usage["ai_credits"] == pytest.approx(0.0182875)


def test_copilot_on_legacy_billing_counts_premium_requests():
    cop = Copilot(usd_per_request=0.04)
    _, first = kinds(cop, COPILOT)
    assert first.cost_usd == pytest.approx(0.08) and first.usage["premium_requests"] == 2
    resumed = COPILOT[:-1] + [{"type": "result", "sessionId": "cop-1", "exitCode": 0, "usage": {"premiumRequests": 3}}]
    _, second = kinds(cop, resumed)
    assert second.cost_usd == pytest.approx(0.04)


def test_copilot_error_event_fails_the_run():
    _, state = kinds(Copilot(), [COPILOT[0], {"type": "session.error", "data": {"message": "Model x is not available."}},
                                 {"type": "result", "sessionId": "cop-1", "exitCode": 1, "usage": {}}])
    assert state.error == "Model x is not available."


def test_codex_failed_turn_keeps_the_error_and_a_later_good_turn_clears_it():
    _, state = kinds(Codex(), CODEX_FAILED)
    assert not state.done and state.error == "model not supported"
    _, state = kinds(Codex(), CODEX_FAILED[:3] + CODEX[4:])
    assert state.done and not state.error


def test_opencode_sums_cost_and_tokens_over_steps_and_reads_an_error():
    _, state = kinds(OpenCode(), OPENCODE)
    assert state.cost_usd == pytest.approx(0.03) and state.usage == {"input": 22, "output": 3, "reasoning": 0}
    _, state = kinds(OpenCode(), [{"type": "error", "sessionID": "ses_2", "error": {
        "name": "APIError", "data": {"message": "upgrade required"}}}])
    assert not state.done and state.error == "upgrade required" and state.session_id == "ses_2"


def test_commands_resume_with_the_clis_own_session_id(tmp_path):
    ref = tmp_path / "ref"
    ref.mkdir()
    s = spec(tmp_path, readable=[ref], session_id="sid", resume=True, model="m1", effort="low")
    td = tmp_path / "tools"
    cop = Copilot(exe="copilot-xyz").command(s, td)
    assert cop[0] == "copilot-xyz" and "--resume=sid" in cop and "--allow-all-tools" in cop
    assert cop[cop.index("--model") + 1] == "m1" and cop[cop.index("--add-dir") + 1] == str(ref.resolve())
    assert cop[cop.index("--reasoning-effort") + 1] == "low"
    assert "--max-ai-credits" not in Copilot(exe="c").command(spec(tmp_path, session_id="sid", resume=True,
                                                                   budget_usd=0.5), td)
    capped = Copilot(exe="c").command(spec(tmp_path, budget_usd=0.5), td)
    assert capped[capped.index("--max-ai-credits") + 1] == "50"
    assert "30" in Copilot(exe="c").command(spec(tmp_path, budget_usd=0.01), td)
    cdx = Codex(exe="codex-xyz").command(s, td)
    assert cdx[:2] == ["codex-xyz", "exec"] and cdx[-3:] == ["resume", "sid", "-"]
    assert cdx[cdx.index("-s") + 1] == "workspace-write" and cdx[cdx.index("--add-dir") + 1] == str(td)
    oc = OpenCode(exe="opencode-xyz").command(s, td)
    assert oc[:2] == ["opencode-xyz", "run"] and oc[oc.index("--session") + 1] == "sid"
    agy = Antigravity(exe="agy-xyz").command(s, td, "line one\nline two")
    assert agy[0] == "agy-xyz" and agy[agy.index("--conversation") + 1] == "sid"
    assert agy[-1] == "-p=line one\nline two" and "--dangerously-skip-permissions" in agy


def test_commands_of_a_new_session_name_no_session(tmp_path):
    s = spec(tmp_path, session_id="made-by-the-strategy")
    td = tmp_path / "tools"
    for backend in (Copilot(), Codex(), OpenCode(), Antigravity()):
        cmd = backend.command(s, td)
        assert "made-by-the-strategy" not in " ".join(cmd)
    assert Copilot().command(s, td)[Copilot().command(s, td).index("--model") + 1] == "auto"
    assert Codex(sandbox=FakeSandbox(enforced=True)).command(s, td).count("--dangerously-bypass-approvals-and-sandbox") == 1


def test_run_sends_rules_tool_docs_and_goal_on_stdin_and_returns_the_clis_session(tmp_path):
    sb = FakeSandbox(lines=["not json", *CODEX])
    events = []
    tool = AgentTool("eval", "measure the draft", "eval [stage]", lambda a: "ok")
    r = Codex(sandbox=sb).run(spec(tmp_path, tools=[tool], session_id="made-by-the-strategy",
                                  on_event=events.append))
    assert r.ok and r.text == "DONE" and r.session_id == "cdx-1" and r.usage["input_tokens"] == 100
    prompt = sb.specs[0].stdin
    assert prompt.endswith("do it") and "Write files only there." in prompt and "eval [stage]: measure the draft" in prompt
    assert events[0].kind == "text" and events[0].payload == {"text": "not json"}
    assert [e.kind for e in events][-1] == "result"


def test_antigravity_gets_the_prompt_in_its_command_not_on_stdin(tmp_path):
    sb = FakeSandbox(lines=AGY)
    r = Antigravity(exe="agy-xyz", sandbox=sb).run(spec(tmp_path))
    assert r.ok and r.text == "DONE" and r.session_id == "agy-1" and r.usage["input_tokens"] == 12877
    assert sb.specs[0].stdin == "" and sb.specs[0].cmd[-1].endswith("do it")


def test_antigravity_tool_steps_carry_the_tool_name_parameters_and_output():
    events = []
    state = RunState()
    for line in AGY:
        events += Antigravity().events(line, state)
    call = next(e for e in events if e.kind == "tool_call")
    result = next(e for e in events if e.kind == "tool_result")
    assert call.payload["name"] == "run_command" and call.payload["input"] == {"CommandLine": "echo hi"}
    assert result.payload["text"].endswith("hi\r\n") and not result.payload["error"]


def test_antigravity_failed_result_is_the_error():
    _, state = kinds(Antigravity(), [AGY[0], {"event": "result", "result": {"status": "ERROR",
                                                                            "error": "quota reached"}}])
    assert not state.done and state.error == "quota reached"


def test_run_without_a_result_fails_with_exit_code_and_stderr(tmp_path):
    r = Copilot(sandbox=FakeSandbox(lines=COPILOT[:2], rc=3)).run(spec(tmp_path))
    assert not r.ok and r.error.startswith("exit 3") and "boom on stderr" in r.error
    assert r.session_id == "cop-1" and r.text == ""


def test_run_reports_the_clis_own_error(tmp_path):
    r = Codex(sandbox=FakeSandbox(lines=CODEX_FAILED, rc=1)).run(spec(tmp_path))
    assert not r.ok and r.error == "model not supported" and r.session_id == "cdx-2"


def test_agent_llm_is_one_run_without_groundhog_tools():
    sb = FakeSandbox(lines=CODEX)
    out = AgentLLM(Codex(sandbox=sb)).complete("What is 2 + 2?", system="Be terse.")
    assert out.text == "DONE" and not out.error
    prompt = sb.specs[0].stdin
    assert "Be terse." in prompt and "What is 2 + 2?" in prompt and "Run tools with your shell" not in prompt


def test_registry_picks_by_name_env_and_what_is_installed(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("GROUNDHOG_BACKEND", raising=False)
    monkeypatch.delenv("GROUNDHOG_MODEL", raising=False)
    monkeypatch.setattr(agents.shutil, "which", lambda exe: "/bin/" + exe if exe in ("codex", "opencode") else None)
    assert agents.installed() == ["codex", "opencode"] and agents.default_backend() == "codex"
    assert isinstance(agents.make_agent(), Codex) and agents.make_agent().model == "gpt-6-luna"
    assert isinstance(agents.make_llm("copilot"), AgentLLM)
    monkeypatch.setenv("GROUNDHOG_BACKEND", "copilot")
    monkeypatch.setenv("GROUNDHOG_MODEL", "m2")
    agent = agents.make_agent()
    assert isinstance(agent, Copilot) and agent.model == "m2"
    assert agents.make_llm("claude").model == "m2"
    with pytest.raises(SystemExit, match="unknown backend"):
        agents.make_agent("nope")
    monkeypatch.delenv("GROUNDHOG_BACKEND")
    monkeypatch.setattr(agents.shutil, "which", lambda exe: None)
    with pytest.raises(SystemExit, match="no agent CLI found"):
        agents.default_backend()
    agy = tmp_path / "agy" / "bin" / "agy.exe"
    agy.parent.mkdir(parents=True)
    agy.write_text("", encoding="utf-8")
    assert agents.installed() == ["antigravity"] and Antigravity().program() == str(agy)
