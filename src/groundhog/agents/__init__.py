"""Agent backends by name. A run picks one backend; it does the agent sessions
and, as a single-turn LLM, the learnings work.

    $GROUNDHOG_BACKEND  the backend when none is named (else the first one installed)
    $GROUNDHOG_MODEL    the model when none is named (else the backend's default)
"""

from __future__ import annotations

import os
import shutil
from importlib import import_module
from pathlib import Path
from typing import Any, Optional

BACKENDS = {
    "claude": ("groundhog.agents.claude_code", "ClaudeCode", "claude"),
    "copilot": ("groundhog.agents.copilot", "Copilot", "copilot"),
    "codex": ("groundhog.agents.codex", "Codex", "codex"),
    "antigravity": ("groundhog.agents.antigravity", "Antigravity", "agy"),
    "opencode": ("groundhog.agents.opencode", "OpenCode", "opencode"),
}


def find(exe: str):
    if shutil.which(exe):
        return shutil.which(exe)
    # Antigravity's installer does not put agy on PATH on Windows until `agy install`.
    local = Path(os.environ.get("LOCALAPPDATA") or "/nonexistent") / "agy" / "bin" / "agy.exe"
    return str(local) if exe == "agy" and local.exists() else None


def installed() -> list[str]:
    return [name for name, (_, _, exe) in BACKENDS.items() if find(exe)]


def default_backend() -> str:
    name = os.environ.get("GROUNDHOG_BACKEND")
    if name:
        return name
    found = installed()
    if not found:
        raise SystemExit(f"no agent CLI found on PATH; install one of: {', '.join(BACKENDS)}")
    return found[0]


def backend_class(name: Optional[str] = None):
    name = name or default_backend()
    if name not in BACKENDS:
        raise SystemExit(f"unknown backend {name!r}; backends: {', '.join(BACKENDS)}")
    module, cls, _ = BACKENDS[name]
    return getattr(import_module(module), cls)


def backend_name(agent: Any) -> Optional[str]:
    """The registry name of an agent backend instance, None if it is not registered."""
    cls = type(agent)
    for name, (module, cls_name, _) in BACKENDS.items():
        if cls.__module__ == module and cls.__name__ == cls_name:
            return name
    return None


def make_agent(name: Optional[str] = None, model: Optional[str] = None, **kw: Any):
    model = model or os.environ.get("GROUNDHOG_MODEL")
    if model:
        kw["model"] = model
    return backend_class(name)(**kw)


def make_llm(name: Optional[str] = None, model: Optional[str] = None):
    """The backend as a single-turn LLM."""
    name = name or default_backend()
    model = model or os.environ.get("GROUNDHOG_MODEL")
    if name == "claude":
        from groundhog.agents.claude_code import ClaudeLLM
        return ClaudeLLM(**({"model": model} if model else {}))
    from groundhog.agents.cli_agent import AgentLLM
    return AgentLLM(make_agent(name, model))
