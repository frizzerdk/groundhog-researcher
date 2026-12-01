"""Agent backends run a CLI agent on a goal inside a workspace.

Backends are thin adapters: they build the CLI command, hand it to a sandbox,
and normalize the event stream. Tools reach the agent as one command it runs
with its shell; the referee executes each call host-side.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence


@dataclass
class AgentTool:
    """A command the agent can call. `fn(args: list[str]) -> str` runs host-side."""

    name: str
    description: str
    usage: str
    fn: Callable[[list], str]


@dataclass
class AgentEvent:
    """One normalized event. `kind`: text, tool_call, tool_result, usage, result, error."""

    kind: str
    payload: Mapping[str, Any]
    cost_usd: float = 0.0
    raw: Optional[Mapping[str, Any]] = None


@dataclass
class AgentSpec:
    goal: str
    workspace: Path
    readable: Sequence[Path] = ()
    tools: Sequence[AgentTool] = ()
    model: Optional[str] = None
    effort: Optional[str] = None
    max_turns: Optional[int] = None
    budget_usd: Optional[float] = None
    timeout_s: Optional[float] = None
    session_id: Optional[str] = None
    resume: bool = False
    env: Mapping[str, str] = field(default_factory=dict)
    on_event: Optional[Callable[[AgentEvent], None]] = None


@dataclass
class AgentResult:
    ok: bool
    text: str = ""
    error: str = ""
    session_id: Optional[str] = None
    cost_usd: float = 0.0
    turns: int = 0
    seconds: float = 0.0
    usage: Mapping[str, Any] = field(default_factory=dict)


class AgentBackend(ABC):
    name: str = "agent"

    @abstractmethod
    def run(self, spec: AgentSpec) -> AgentResult: ...


@dataclass
class LLMResult:
    text: str
    cost_usd: float = 0.0
    usage: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""


class LLM(ABC):
    """A single-turn completion backend."""

    name: str = "llm"

    @abstractmethod
    def complete(self, prompt: str, system: str = "") -> LLMResult: ...
