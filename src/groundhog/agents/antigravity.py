"""Google Antigravity CLI as an agent backend (`agy -p --output-format stream-json`).

Antigravity replaced the Gemini CLI for personal Google accounts. Models carry
their effort in the name (`gemini-4-hydrogen-low`); `agy models` lists them, with
the Claude models the account also has. The list changes often, so there is no
default here: without a model the CLI uses its own. It reports tokens and no
cost, so `cost_usd` stays 0.

A headless run cannot ask for permission, and a shell command needs one, so
the agent runs with `--dangerously-skip-permissions`: the workspace boundary is
only stated in the prompt unless the sandbox holds it. `agy` takes no prompt on
stdin; it is a native program, so a multi-line argument arrives whole.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from groundhog.agents.cli_agent import CliAgent, RunState
from groundhog.base.agent import AgentEvent, AgentSpec

TEXT_STEPS = ("user_input", "agent_response")


@dataclass
class Antigravity(CliAgent):
    model: Optional[str] = None
    exe: str = "agy"
    name: str = "antigravity"
    prompt_on_stdin = False

    def program(self) -> str:
        from groundhog.agents import find
        return find(self.exe) or self.exe

    def command(self, spec: AgentSpec, tool_dir: Path, prompt: str = "") -> list[str]:
        cmd = [self.program(), "--output-format", "stream-json", "--dangerously-skip-permissions"]
        if spec.model or self.model:
            cmd += ["--model", spec.model or self.model]
        if spec.effort or self.effort:
            cmd += ["--effort", spec.effort or self.effort]
        for d in [*spec.readable, tool_dir]:
            cmd += ["--add-dir", str(Path(d).resolve())]
        if spec.session_id and spec.resume:
            cmd += ["--conversation", spec.session_id]
        return cmd + list(self.extra_args) + [f"-p={prompt}"]

    def events(self, raw: dict, state: RunState) -> list[AgentEvent]:
        event = raw.get("event", "")
        if event == "init":
            state.session_id = raw.get("conversation_id") or state.session_id
            return [AgentEvent("start", {"session_id": state.session_id,
                                         "model": (raw.get("init") or {}).get("model")}, raw=raw)]
        if event == "step_update":
            step = raw.get("step_update") or {}
            kind, done = step.get("step_type"), step.get("state") in ("DONE", "ERROR")
            if kind == "agent_response":
                delta = step.get("text_delta") or ""
                state.text = state.text + delta if state.streaming else delta
                state.streaming = not done
                if done:
                    state.turns += 1
                return [AgentEvent("text", {"text": delta}, raw=raw)] if delta.strip() else []
            if kind in TEXT_STEPS or kind is None:
                return []
            info = step.get("tool_info") or {}
            name = step.get("tool_name") or info.get("name") or kind
            if done:
                return [AgentEvent("tool_result", {"id": step.get("step_index"), "error": step.get("state") == "ERROR",
                                                   "text": str(info.get("output") or "")[:4000]}, raw=raw)]
            return [AgentEvent("tool_call", {"id": step.get("step_index"), "name": name,
                                             "input": info.get("parameters")}, raw=raw)]
        if event == "result":
            result = raw.get("result") or {}
            state.session_id = result.get("conversation_id") or state.session_id
            state.usage = result.get("usage") or {}
            state.turns = int(result.get("num_turns") or state.turns)
            if result.get("status") == "SUCCESS":
                state.done = True
                state.error = ""
                state.text = (result.get("response") or state.text).strip()
            else:
                state.error = str(result.get("error") or result.get("response") or result.get("status"))[:2000]
            return [AgentEvent("result", {"ok": state.done, "text": state.text, "turns": state.turns,
                                          "usage": state.usage}, raw=raw)]
        if event == "error":
            state.error = str(raw.get("error") or raw.get("message") or raw)[:2000]
            return [AgentEvent("error", {"error": state.error}, raw=raw)]
        return []
