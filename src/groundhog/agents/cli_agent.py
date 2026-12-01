"""The shared run of a CLI agent that prints one JSON event per line.

A backend gives the command and turns each raw event into normalized events.
The prompt goes in on stdin: npm's .cmd shims cut a multi-line argument at the
first newline. A CLI that takes no prompt on stdin sets `prompt_on_stdin` False
and puts the prompt in its command. These CLIs have no system prompt option, so the workspace rules
and the tool docs lead every prompt. A CLI that names its own sessions returns
its id in the result; the caller resumes with that id.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from groundhog.agents.mailbox import Mailbox
from groundhog.base.agent import LLM, AgentBackend, AgentEvent, AgentResult, AgentSpec, LLMResult
from groundhog.base.sandbox import Sandbox, SandboxSpec
from groundhog.sandboxes.local import LocalSandbox


@dataclass
class RunState:
    """What one run has shown so far. `events` fills it in."""

    session_id: Optional[str] = None
    text: str = ""
    error: str = ""
    done: bool = False
    streaming: bool = False
    units: float = 0.0
    turns: int = 0
    cost_usd: float = 0.0
    usage: dict = field(default_factory=dict)


@dataclass
class CliAgent(AgentBackend):
    model: Optional[str] = None
    exe: str = ""
    effort: Optional[str] = None
    sandbox: Sandbox = field(default_factory=LocalSandbox)
    extra_args: Sequence[str] = ()
    name: str = "cli_agent"
    prompt_on_stdin = True
    # A resumed session reports the total of the whole session. Remember each
    # session's last total so every run reports its own share.
    _session_total: dict = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def command(self, spec: AgentSpec, tool_dir: Path, prompt: str = "") -> list[str]:
        raise NotImplementedError

    def events(self, raw: dict, state: RunState) -> list[AgentEvent]:
        raise NotImplementedError

    def program(self) -> str:
        return shutil.which(self.exe) or self.exe

    def run_share(self, session_id: Optional[str], total: float) -> float:
        with self._lock:
            before = self._session_total.get(session_id, 0.0)
            self._session_total[session_id] = total
        return max(0.0, total - before)

    def run(self, spec: AgentSpec) -> AgentResult:
        t0 = time.monotonic()
        emit = spec.on_event or (lambda e: None)
        # The session remembers the tool path from its first run, and its id is
        # not known before that run: key the tool dir on the workspace.
        key = hashlib.sha1(str(Path(spec.workspace).resolve()).encode("utf-8")).hexdigest()[:12]
        td = Path(tempfile.gettempdir()) / f"gh-tools-{key}"
        shutil.rmtree(td, ignore_errors=True)
        td.mkdir(parents=True)
        try:
            return self._run(spec, td, emit, t0)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def _run(self, spec: AgentSpec, td: Path, emit, t0: float) -> AgentResult:
        state = RunState(session_id=spec.session_id if spec.resume else None)
        with Mailbox(td, spec.tools, on_call=lambda *a: emit(tool_event(*a))) as box:
            prompt = system_prompt(spec, box if spec.tools else None) + "\n\n" + spec.goal
            proc = self.sandbox.start(SandboxSpec(
                cmd=self.command(spec, td, prompt), workdir=Path(spec.workspace), readable=spec.readable,
                env=dict(spec.env), stdin=prompt if self.prompt_on_stdin else "", timeout_s=spec.timeout_s))
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    emit(AgentEvent("text", {"text": line}, raw={"line": line}))
                    continue
                if not isinstance(raw, dict):
                    continue
                for ev in self.events(raw, state):
                    emit(ev)
            rc = proc.wait()
        seconds = time.monotonic() - t0
        ok = state.done and not state.error
        error = ""
        if not ok:
            error = state.error or ("timeout" if getattr(proc, "timed_out", False) else f"exit {rc}")
            if not state.error:
                error = f"{error}: {getattr(proc, 'stderr_text', lambda: '')()[-2000:]}".strip(": ")
        return AgentResult(ok=ok, text=state.text if ok else "", error=error, session_id=state.session_id,
                           cost_usd=state.cost_usd, turns=state.turns, seconds=seconds, usage=state.usage)


@dataclass
class AgentLLM(LLM):
    """A single-turn completion from an agent CLI: one session in an empty
    directory with no groundhog tools. The CLI's own tools stay on."""

    agent: AgentBackend
    model: Optional[str] = None
    effort: Optional[str] = None
    timeout_s: float = 600.0
    name: str = "agent_llm"

    def complete(self, prompt: str, system: str = "") -> LLMResult:
        goal = ((system + "\n\n") if system else "") + prompt + NO_TOOLS
        with tempfile.TemporaryDirectory(prefix="gh-llm-") as td:
            r = self.agent.run(AgentSpec(goal=goal, workspace=Path(td), model=self.model,
                                         effort=self.effort, timeout_s=self.timeout_s))
        return LLMResult(r.text if r.ok else "", cost_usd=r.cost_usd, usage=r.usage, error=r.error)


NO_TOOLS = "\n\nAnswer directly in your reply. Do not run commands and do not read or write files."


def system_prompt(spec: AgentSpec, box: Optional[Mailbox]) -> str:
    parts = [f"Your workspace is {Path(spec.workspace).resolve()}. Write files only there."]
    if spec.readable:
        parts.append("You may read, never write: " + ", ".join(str(Path(p).resolve()) for p in spec.readable))
    if box is not None:
        parts.append(box.docs())
        if os.name == "nt":
            parts.append("In PowerShell a quoted program needs the call operator: & " + box.command() + " <tool> [args]")
    return "\n\n".join(parts)


def tool_event(tool: str, args: list, out: dict, seconds: float) -> AgentEvent:
    return AgentEvent("gh_tool", {"tool": tool, "args": args, "ok": out.get("ok"),
                                  "text": out.get("text", "")[:4000], "seconds": round(seconds, 2)})
