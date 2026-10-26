"""The sandbox runs an attempt-making process with limited file access.

One component for every backend. `enforced` tells the backend whether the
sandbox itself holds the boundary; if not, the backend adds its CLI's own
permission rules as the boundary.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Mapping, Optional, Sequence


@dataclass
class SandboxSpec:
    cmd: Sequence[str]
    workdir: Path
    readable: Sequence[Path] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    stdin: str = ""
    network: Sequence[str] = ()
    timeout_s: Optional[float] = None


class SandboxProcess(ABC):
    stdout: IO[str]

    @abstractmethod
    def wait(self) -> int: ...

    @abstractmethod
    def kill(self) -> None: ...


class Sandbox(ABC):
    name: str = "sandbox"
    enforced: bool = False

    @abstractmethod
    def start(self, spec: SandboxSpec) -> SandboxProcess: ...
