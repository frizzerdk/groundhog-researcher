"""groundhog: LLM-driven iterative optimization with an immutable attempt record.

    from groundhog import Task, Data, Split, Stage, Output, StageFailed, Run, AgentAttempt, make_agent
    from groundhog.loop import loop
"""

from importlib import import_module

__version__ = "0.4.0"

_EXPORTS = {
    "Task": "groundhog.base.task", "Data": "groundhog.base.task", "Split": "groundhog.base.task",
    "Stage": "groundhog.base.task", "Output": "groundhog.base.task",
    "StageFailed": "groundhog.base.task", "StageContext": "groundhog.base.task",
    "DONE": "groundhog.base.history", "FAILED": "groundhog.base.history",
    "Strategy": "groundhog.base.strategy", "Config": "groundhog.base.strategy",
    "param": "groundhog.base.strategy",
    "Run": "groundhog.core.run",
    "AgentAttempt": "groundhog.strategies.agent", "ClaudeCode": "groundhog.agents.claude_code",
    "Copilot": "groundhog.agents.copilot", "Codex": "groundhog.agents.codex",
    "OpenCode": "groundhog.agents.opencode",
    "Antigravity": "groundhog.agents.antigravity",
    "make_agent": "groundhog.agents", "make_llm": "groundhog.agents",
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'groundhog' has no attribute {name!r}")
