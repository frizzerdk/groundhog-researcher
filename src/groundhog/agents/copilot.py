"""GitHub Copilot CLI as an agent backend (`copilot --output-format json`).

Copilot bills AI credits: each model call costs its tokens at the model's price,
and one credit is $0.01. The CLI reports the session's total in nano AI units
(10^9 = 1 credit); `cost_usd` is the run's share times `usd_per_credit`. A plan
still on the legacy billing reports premium requests instead; then `cost_usd`
is the run's requests times `usd_per_request`.

Copilot's file tools keep to the working directory and the `--add-dir`
directories; its shell tool is not confined, so the read-only rule on
`readable` is only stated in the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from groundhog.agents.cli_agent import CliAgent, RunState
from groundhog.base.agent import AgentEvent, AgentSpec


@dataclass
class Copilot(CliAgent):
    model: Optional[str] = "auto"
    exe: str = "copilot"
    usd_per_credit: float = 0.01
    usd_per_request: float = 0.04
    name: str = "copilot"

    def command(self, spec: AgentSpec, tool_dir: Path, prompt: str = "") -> list[str]:
        cmd = [self.program(), "--output-format", "json", "--allow-all-tools", "--no-ask-user",
               "--no-custom-instructions", "--disable-builtin-mcps", "--no-auto-update",
               "--model", spec.model or self.model or "auto"]
        for d in spec.readable:
            cmd += ["--add-dir", str(Path(d).resolve())]
        if spec.effort or self.effort:
            cmd += ["--reasoning-effort", spec.effort or self.effort]
        if spec.session_id and spec.resume:
            cmd += [f"--resume={spec.session_id}"]
        elif spec.budget_usd:
            # The CLI takes no cap under 30 credits. The cap counts the whole session, so a resumed
            # one would start with it partly spent.
            cmd += ["--max-ai-credits", str(max(30, round(spec.budget_usd / self.usd_per_credit)))]
        return cmd + list(self.extra_args)

    def events(self, raw: dict, state: RunState) -> list[AgentEvent]:
        t = raw.get("type", "")
        data = raw.get("data") or {}
        if t == "session.start":
            state.session_id = data.get("sessionId") or state.session_id
            return [AgentEvent("start", {"session_id": state.session_id}, raw=raw)]
        if t == "assistant.message":
            state.turns += 1
            out = []
            if data.get("content"):
                state.text = data["content"]
                out.append(AgentEvent("text", {"text": data["content"]}, raw=raw))
            for c in data.get("toolRequests") or []:
                out.append(AgentEvent("tool_call", {"id": c.get("toolCallId"), "name": c.get("name"),
                                                     "input": c.get("arguments")}, raw=raw))
            return out
        if t == "tool.execution_complete":
            result = data.get("result") or {}
            return [AgentEvent("tool_result", {"id": data.get("toolCallId"), "error": not data.get("success"),
                                               "text": str(result.get("content", ""))[:4000]}, raw=raw)]
        if t == "session.usage_checkpoint":
            state.units = float(data.get("totalNanoAiu") or state.units)
            return []
        if t == "result":
            state.session_id = raw.get("sessionId") or state.session_id
            usage = raw.get("usage") or {}
            state.done = True
            if raw.get("exitCode"):
                state.error = state.error or f"exit {raw.get('exitCode')}"
            if state.units:
                credits = self.run_share(state.session_id, state.units) / 1e9
                state.cost_usd = credits * self.usd_per_credit
                state.usage = {**usage, "ai_credits": credits}
            else:
                requests = self.run_share(state.session_id, float(usage.get("premiumRequests") or 0))
                state.cost_usd = requests * self.usd_per_request
                state.usage = {**usage, "premium_requests": requests}
            return [AgentEvent("result", {"ok": not state.error, "text": state.text, "turns": state.turns,
                                          "usage": state.usage}, cost_usd=state.cost_usd, raw=raw)]
        if t.endswith("error"):
            state.error = str(data.get("message") or data.get("error") or data or raw)[:2000]
            return [AgentEvent("error", {"error": state.error}, raw=raw)]
        return []
