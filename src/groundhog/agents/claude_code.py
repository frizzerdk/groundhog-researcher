"""Claude Code CLI as an agent backend (`claude -p`, stream-json).

When the sandbox does not hold the boundary itself, Claude's own rules do:
restricted mode (user/project settings ignored, file tools confined to the
working directories), `dontAsk` with no prompts, and deny rules on every
read-only directory. The shell tool is not confined by these rules.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from groundhog.agents.mailbox import Mailbox
from groundhog.base.agent import LLM, AgentBackend, AgentEvent, AgentResult, AgentSpec, LLMResult
from groundhog.base.sandbox import Sandbox, SandboxSpec
from groundhog.core.util import run_killable
from groundhog.sandboxes.local import LocalSandbox

TOOLS = ("Bash", "Read", "Write", "Edit", "Glob", "Grep")


def rule_path(p: Path) -> str:
    """Claude permission-rule form of an absolute path: //c/Users/... on Windows."""
    s = Path(p).resolve().as_posix()
    if len(s) > 1 and s[1] == ":":
        s = s[0].lower() + s[2:]
    return "//" + s.lstrip("/")


def new_session_id() -> str:
    return str(uuid.uuid4())


def available(exe: str = "claude") -> bool:
    return shutil.which(exe) is not None


@dataclass
class ClaudeCode(AgentBackend):
    model: str = "haiku"
    exe: str = "claude"
    effort: Optional[str] = None
    tools: Sequence[str] = TOOLS
    sandbox: Sandbox = field(default_factory=LocalSandbox)
    extra_args: Sequence[str] = ()
    name: str = "claude_code"
    # On --resume, total_cost_usd counts the whole session. Remember each
    # session's last total so every run reports its own cost.
    _session_cost: dict = field(default_factory=dict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _run_cost(self, session_id: Optional[str], total: float) -> float:
        with self._lock:
            before = self._session_cost.get(session_id, 0.0)
            self._session_cost[session_id] = total
        return max(0.0, total - before)

    def command(self, spec: AgentSpec, system_file: Path) -> list[str]:
        exe = shutil.which(self.exe) or self.exe
        cmd = [exe, "-p", "--output-format", "stream-json", "--verbose",
               "--model", spec.model or self.model, "--strict-mcp-config",
               "--append-system-prompt-file", str(system_file)]
        if not self.sandbox.enforced:
            deny = [f"{t}({rule_path(d)}/**)" for d in spec.readable for t in ("Edit", "Write")]
            cmd += ["--restricted", "--tools", ",".join(self.tools),
                    "--permission-mode", "dontAsk", "--permission-prompts", "none",
                    "--allowedTools", ",".join(self.tools)]
            if deny:
                cmd += ["--disallowedTools", ",".join(deny)]
        else:
            cmd += ["--permission-mode", "bypassPermissions"]
        for d in spec.readable:
            cmd += ["--add-dir", str(Path(d).resolve())]
        if spec.effort or self.effort:
            cmd += ["--effort", spec.effort or self.effort]
        if spec.budget_usd:
            cmd += ["--max-budget-usd", str(spec.budget_usd)]
        if spec.session_id and spec.resume:
            cmd += ["--resume", spec.session_id]
        elif spec.session_id:
            cmd += ["--session-id", spec.session_id]
        return cmd + list(self.extra_args)

    def run(self, spec: AgentSpec) -> AgentResult:
        t0 = time.monotonic()
        emit = spec.on_event or (lambda e: None)
        # A resumed session remembers the tool paths from its first run, so the
        # tool dir is keyed on the session id, not made fresh per run.
        td = (Path(tempfile.gettempdir()) / f"gh-tools-{spec.session_id}" if spec.session_id
              else Path(tempfile.mkdtemp(prefix="gh-tools-")))
        shutil.rmtree(td, ignore_errors=True)
        td.mkdir(parents=True)
        try:
            return self._run(spec, td, emit, t0)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def _run(self, spec: AgentSpec, td: Path, emit, t0: float) -> AgentResult:
        with Mailbox(td, spec.tools, on_call=lambda *a: emit(_tool_event(*a))) as box:
            # A file, not an argument: npm's claude.cmd shim cuts multi-line argv at the first newline.
            system = td / "system.md"
            system.write_text(_system_prompt(spec, box if spec.tools else None), encoding="utf-8")
            proc = self.sandbox.start(SandboxSpec(
                cmd=self.command(spec, system), workdir=Path(spec.workspace),
                readable=spec.readable, env={**_long_tool_calls(spec), **spec.env}, stdin=spec.goal,
                timeout_s=spec.timeout_s))
            final: dict = {}
            run_cost = 0.0
            session_id = spec.session_id
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError:
                    emit(AgentEvent("text", {"text": line}, raw={"line": line}))
                    continue
                session_id = raw.get("session_id") or session_id
                for ev in normalize(raw):
                    if ev.kind == "result":
                        ev = dataclasses.replace(ev, cost_usd=self._run_cost(session_id, ev.cost_usd))
                        run_cost = ev.cost_usd
                    emit(ev)
                if raw.get("type") == "result":
                    final = raw
            rc = proc.wait()
        seconds = time.monotonic() - t0
        if not final:
            err = "timeout" if getattr(proc, "timed_out", False) else f"exit {rc}"
            tail = getattr(proc, "stderr_text", lambda: "")()[-2000:]
            return AgentResult(ok=False, error=f"{err}: {tail}".strip(), session_id=session_id,
                               seconds=seconds)
        ok = final.get("subtype") == "success" and not final.get("is_error")
        return AgentResult(
            ok=ok, text=final.get("result", "") or "", session_id=final.get("session_id", session_id),
            error="" if ok else str(final.get("result") or final.get("subtype")),
            cost_usd=run_cost, turns=int(final.get("num_turns") or 0),
            seconds=seconds, usage=final.get("usage") or {})


@dataclass
class ClaudeLLM(LLM):
    """One `claude -p` turn with every tool off and no saved session."""

    model: str = "haiku"
    exe: str = "claude"
    effort: Optional[str] = None
    timeout_s: float = 600.0
    name: str = "claude_llm"

    def complete(self, prompt: str, system: str = "") -> LLMResult:
        exe = shutil.which(self.exe) or self.exe
        with tempfile.TemporaryDirectory(prefix="gh-llm-") as td:
            cmd = [exe, "-p", "--output-format", "json", "--model", self.model, "--tools", "",
                   "--restricted", "--strict-mcp-config", "--no-session-persistence"]
            if system:
                # A file, not an argument: npm's claude.cmd shim cuts multi-line argv at the first newline.
                (Path(td) / "system.md").write_text(system, encoding="utf-8")
                cmd += ["--system-prompt-file", str(Path(td) / "system.md")]
            if self.effort:
                cmd += ["--effort", self.effort]
            try:
                p = run_killable(cmd, self.timeout_s, input=prompt, cwd=td, text=True,
                                 encoding="utf-8", errors="replace")
            except subprocess.TimeoutExpired:
                return LLMResult("", error="timeout")
        try:
            raw = json.loads(p.stdout)
        except json.JSONDecodeError:
            return LLMResult("", error=f"exit {p.returncode}: {(p.stderr or p.stdout)[-2000:]}".strip())
        ok = raw.get("subtype") == "success" and not raw.get("is_error")
        return LLMResult(raw.get("result", "") if ok else "", cost_usd=float(raw.get("total_cost_usd") or 0.0),
                         usage=raw.get("usage") or {}, error="" if ok else str(raw.get("result") or raw.get("subtype")))


def _long_tool_calls(spec: AgentSpec) -> dict[str, str]:
    """Claude's Bash tool stops a command after 10 min at most; an `eval` call can
    run the whole ladder for longer. Let a shell call last as long as the session."""
    if not spec.tools:
        return {}
    return {"BASH_MAX_TIMEOUT_MS": str(int((spec.timeout_s or 7200) * 1000))}


def _system_prompt(spec: AgentSpec, box: Optional[Mailbox]) -> str:
    parts = [f"Your workspace is {Path(spec.workspace).resolve()}. Write files only there."]
    if spec.readable:
        parts.append("You may read, never write: " + ", ".join(str(Path(p).resolve()) for p in spec.readable))
    if box is not None:
        parts.append(box.docs())
    return "\n\n".join(parts)


def _tool_event(tool: str, args: list, out: dict, seconds: float) -> AgentEvent:
    return AgentEvent("gh_tool", {"tool": tool, "args": args, "ok": out.get("ok"),
                                  "text": out.get("text", "")[:4000], "seconds": round(seconds, 2)})


def normalize(raw: dict) -> list[AgentEvent]:
    t = raw.get("type")
    if t == "assistant":
        out = []
        for c in raw.get("message", {}).get("content", []) or []:
            if c.get("type") == "text":
                out.append(AgentEvent("text", {"text": c.get("text", "")}, raw=raw))
            elif c.get("type") == "tool_use":
                out.append(AgentEvent("tool_call", {"id": c.get("id"), "name": c.get("name"),
                                                     "input": c.get("input")}, raw=raw))
            elif c.get("type") == "thinking":
                out.append(AgentEvent("thinking", {"text": c.get("thinking", "")}, raw=raw))
        return out
    if t == "user":
        content = raw.get("message", {}).get("content", [])
        out = []
        for c in content if isinstance(content, list) else []:
            if c.get("type") == "tool_result":
                body = c.get("content")
                if isinstance(body, list):
                    body = "\n".join(b.get("text", "") for b in body if isinstance(b, dict))
                out.append(AgentEvent("tool_result", {"id": c.get("tool_use_id"),
                                                       "error": bool(c.get("is_error")),
                                                       "text": str(body)[:4000]}, raw=raw))
        return out
    if t == "result":
        return [AgentEvent("result", {"ok": raw.get("subtype") == "success" and not raw.get("is_error"),
                                      "text": raw.get("result", ""), "turns": raw.get("num_turns"),
                                      "usage": raw.get("usage")},
                           cost_usd=float(raw.get("total_cost_usd") or 0.0), raw=raw)]
    if t == "system" and raw.get("subtype") == "init":
        return [AgentEvent("start", {"model": raw.get("model"), "session_id": raw.get("session_id"),
                                     "tools": raw.get("tools")}, raw=raw)]
    return []
