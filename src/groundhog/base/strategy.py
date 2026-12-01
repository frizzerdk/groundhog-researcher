"""A strategy is any action that moves the run forward.

It receives the toolkit and an optional config. It may make an attempt, update
learnings, or both. Strategies own their full loop.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from typing import Any, Optional


def param(default: Any, description: str) -> Any:
    """A self-documenting config field."""
    if isinstance(default, (list, dict, set)):
        return dataclasses.field(default_factory=lambda: type(default)(default),
                                 metadata={"description": description})
    return dataclasses.field(default=default, metadata={"description": description})


@dataclasses.dataclass
class Config:
    def describe(self) -> list[tuple[str, Any, str]]:
        return [(f.name, getattr(self, f.name), f.metadata.get("description", ""))
                for f in dataclasses.fields(self)]

    def merged(self, override: Optional["Config | dict"]) -> "Config":
        if override is None:
            return self
        if isinstance(override, Config):
            override = {f.name: getattr(override, f.name) for f in dataclasses.fields(override)}
        return dataclasses.replace(self, **override)


class Strategy(ABC):
    Config = Config

    def __init__(self, config: Optional[Config] = None, **overrides: Any):
        base = config if config is not None else type(self).Config()
        self.config = base.merged(overrides or None)

    @property
    def name(self) -> str:
        return type(self).__name__

    @abstractmethod
    def __call__(self, toolkit: Any, config: Optional[Config] = None) -> Any: ...
