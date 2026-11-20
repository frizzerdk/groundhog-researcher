"""OpenCode CLI as an agent backend (`opencode run --format json`).

Models are `provider/model`; with no model OpenCode uses its configured default.
OpenCode runs with its permission prompts off, so the workspace boundary is only
stated in the prompt unless the sandbox holds it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from groundhog.agents.cli_agent import CliAgent, RunState
from groundhog.base.agent import AgentEvent, AgentSpec


@dataclass
class OpenCode(CliAgent):
    model: Optional[str] = None
    exe: str = "opencode"
    name: str = "opencode"

    def command(self, spec: AgentSpec, tool_dir: Path, prompt: str = "") -> list[str]:
        cmd = [self.program(), "run", "--format", "json", "--dangerously-skip-permissions"]
        if spec.model or self.model:
            cmd += ["--model", spec.model or self.model]
        if spec.effort or self.effort:
            cmd += ["--variant", spec.effort or self.effort]
        if spec.session_id and spec.resume:
            cmd += ["--session", spec.session_id]
        return cmd + list(self.extra_args)

    def events(self, raw: dict, state: RunState) -> list[AgentEvent]:
        t = raw.get("type", "")
        part = raw.get("part") or {}
        first = state.session_id is None
        state.session_id = raw.get("sessionID") or part.get("sessionID") or state.session_id
        out = [AgentEvent("start", {"session_id": state.session_id}, raw=raw)] if first and state.session_id else []
        if t == "text":
            state.text = part.get("text", "")
            out.append(AgentEvent("text", {"text": state.text}, raw=raw))
        elif t == "reasoning":
            out.append(AgentEvent("thinking", {"text": part.get("text", "")}, raw=raw))
        elif t == "tool_use":
            s = part.get("state") or {}
            out.append(AgentEvent("tool_call", {"id": part.get("callID"), "name": part.get("tool"),
                                                "input": s.get("input")}, raw=raw))
            if s.get("status") in ("completed", "error"):
                out.append(AgentEvent("tool_result", {"id": part.get("callID"), "error": s.get("status") == "error",
                                                      "text": str(s.get("output") or s.get("error") or "")[:4000]},
                                      raw=raw))
        elif t == "step_finish":
            state.turns += 1
            cost = float(part.get("cost") or 0.0)
            state.cost_usd += cost
            tokens = part.get("tokens") or {}
            for k in ("input", "output", "reasoning"):
                state.usage[k] = state.usage.get(k, 0) + int(tokens.get(k) or 0)
            if part.get("reason") != "tool-calls":
                state.done = True
                state.error = ""
            out.append(AgentEvent("usage" if not state.done else "result",
                                  {"ok": True, "text": state.text, "turns": state.turns, "usage": dict(state.usage)},
                                  cost_usd=cost, raw=raw))
        elif t == "error":
            err = raw.get("error") or {}
            data = err.get("data") if isinstance(err, dict) else None
            state.error = str((data or {}).get("message") or err or raw)[:2000]
            state.done = False
            out.append(AgentEvent("error", {"error": state.error}, raw=raw))
        return out
