"""A measurement is one reading of one candidate with one measurement protocol.

It is append-only and lives beside the attempt, joined by the attempt id.
Each protocol part has its own fingerprint; comparability is decided when
measurements are read.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Mapping, Optional, Sequence

PROTOCOL_PARTS = ("stage", "evaluator", "settings", "data", "libs")


@dataclass(frozen=True)
class Protocol:
    """Fingerprints of each protocol part. `stage` is the stage name."""

    stage: str
    evaluator: str
    settings: str
    data: str
    libs: str

    def key(self, parts: Sequence[str] = PROTOCOL_PARTS) -> tuple:
        return tuple(getattr(self, p) for p in parts)


@dataclass(frozen=True)
class Reading:
    value: Any
    label: str = ""
    unit: str = ""
    type: str = "number"


@dataclass
class Measurement:
    id: str
    attempt: str
    protocol: Protocol
    readings: Mapping[str, Reading]
    errors: Sequence[str] = ()
    seed: int = 0
    machine: Mapping[str, str] = field(default_factory=dict)
    sealed: bool = False
    taken_by: str = ""
    started: str = ""
    seconds: float = 0.0
    cost_usd: float = 0.0
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def stage(self) -> str:
        return self.protocol.stage

    def values(self) -> dict:
        return {k: r.value for k, r in self.readings.items()}

    def to_json(self) -> dict:
        d = asdict(self)
        d["readings"] = {k: asdict(r) for k, r in self.readings.items()}
        return d

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> "Measurement":
        d = dict(d)
        d["protocol"] = Protocol(**d["protocol"])
        d["readings"] = {k: Reading(**r) for k, r in d["readings"].items()}
        d["errors"] = tuple(d.get("errors", ()))
        return cls(**d)


@dataclass(frozen=True)
class SameAs:
    """A declaration, made at read time, that two fingerprints of one part are comparable."""

    part: str
    a: str
    b: str
    reason: str


class MeasurementStore(ABC):
    """Append-only store. Sealed measurements sit in a part steering consumers cannot see."""

    @abstractmethod
    def add(self, m: Measurement) -> None: ...

    @abstractmethod
    def all(self, include_sealed: bool = False) -> Iterator[Measurement]: ...

    @abstractmethod
    def declare_same(self, s: SameAs) -> None: ...

    @abstractmethod
    def same_as(self) -> Sequence[SameAs]: ...

    def for_attempt(self, attempt: str, stage: Optional[str] = None,
                    include_sealed: bool = False) -> list[Measurement]:
        return [m for m in self.all(include_sealed)
                if m.attempt == attempt and (stage is None or m.stage == stage)]

    def for_stage(self, stage: str, include_sealed: bool = False) -> list[Measurement]:
        return [m for m in self.all(include_sealed) if m.stage == stage]

