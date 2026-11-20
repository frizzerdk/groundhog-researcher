"""OpenAI Codex CLI as an agent backend (`codex exec --json`).

Codex reports tokens and no cost, so `cost_usd` stays 0 and a spend limit
does not bind. When the sandbox does not hold the boundary itself, Codex's own
`workspace-write` sandbox does: writes go to the workspace and the tool dir.
On Windows that sandbox is weaker than on Linux.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from groundhog.agents.cli_agent import CliAgent, RunState
from groundhog.base.agent import AgentEvent, AgentSpec


@dataclass
class Codex(CliAgent):
    model: Optional[str] = "gpt-6-luna"
    exe: str = "codex"
    name: str = "codex"

    def command(self, spec: AgentSpec, tool_dir: Path, prompt: str = "") -> list[str]:
        cmd = [self.program(), "exec", "--json", "--skip-git-repo-check",
               "-c", "approval_policy=never", "-c", "shell_environment_policy.inherit=all",
               # Without this Codex takes the enclosing git repo as the writable root.
               "-c", "project_root_markers=[]"]
        if self.sandbox.enforced:
            cmd += ["--dangerously-bypass-approvals-and-sandbox"]
        else:
            cmd += ["-s", "workspace-write", "--add-dir", str(tool_dir)]
        if spec.model or self.model:
            cmd += ["-m", spec.model or self.model]
        if spec.effort or self.effort:
            cmd += ["-c", f"model_reasoning_effort={spec.effort or self.effort}"]
        cmd += list(self.extra_args)
        if spec.session_id and spec.resume:
            cmd += ["resume", spec.session_id]
        return cmd + ["-"]

    def events(self, raw: dict, state: RunState) -> list[AgentEvent]:
        t = raw.get("type", "")
        item = raw.get("item") or {}
        kind = item.get("type")
        if t == "thread.started":
            state.session_id = raw.get("thread_id") or state.session_id
            return [AgentEvent("start", {"session_id": state.session_id}, raw=raw)]
        if t == "item.started" and kind == "command_execution":
            return [AgentEvent("tool_call", {"id": item.get("id"), "name": "shell",
                                             "input": {"command": item.get("command")}}, raw=raw)]
        if t == "item.completed":
            if kind == "agent_message":
                state.text = item.get("text", "")
                return [AgentEvent("text", {"text": state.text}, raw=raw)]
            if kind == "reasoning":
                return [AgentEvent("thinking", {"text": item.get("text", "")}, raw=raw)]
            if kind == "command_execution":
                return [AgentEvent("tool_result", {"id": item.get("id"), "error": bool(item.get("exit_code")),
                                                   "text": str(item.get("aggregated_output", ""))[:4000]}, raw=raw)]
            if kind == "error":
                return [AgentEvent("text", {"text": str(item.get("message", ""))}, raw=raw)]
            if kind:
                return [AgentEvent("tool_call", {"id": item.get("id"), "name": kind,
                                                 "input": {k: v for k, v in item.items() if k not in ("id", "type")}},
                                   raw=raw)]
            return []
        if t == "turn.completed":
            state.done = True
            state.error = ""
            state.turns += 1
            state.usage = raw.get("usage") or {}
            return [AgentEvent("result", {"ok": True, "text": state.text, "turns": state.turns,
                                          "usage": state.usage}, raw=raw)]
        if t in ("turn.failed", "error"):
            err = raw.get("error")
            state.error = str((err.get("message") if isinstance(err, dict) else err) or raw.get("message") or raw)[:2000]
            return [AgentEvent("error", {"error": state.error}, raw=raw)]
        return []
