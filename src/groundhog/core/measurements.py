"""Append-only measurement store on files: one JSON file per measurement.

Layout under the store root:
    open/<aa>/<attempt>/<id>.json     readable by steering consumers
    sealed/<aa>/<attempt>/<id>.json   test-split readings; never mounted for agents
    same_as.jsonl                     comparability declarations
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from groundhog.base.measurement import Measurement, MeasurementStore, SameAs
from groundhog.core.util import append_line, atomic_write


def new_id(prefix: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{prefix}{ts}-{uuid.uuid4().hex[:8]}"


class FileMeasurementStore(MeasurementStore):
    def __init__(self, root: Path):
        self.root = Path(root)
        self.open_dir = self.root / "open"
        self.sealed_dir = self.root / "sealed"
        self._cache: dict[Path, tuple[int, Measurement]] = {}
        self._lock = threading.Lock()

    def _path(self, m: Measurement) -> Path:
        base = self.sealed_dir if m.sealed else self.open_dir
        return base / m.attempt[:2] / m.attempt / f"{m.id}.json"

    def add(self, m: Measurement) -> None:
        p = self._path(m)
        if p.exists():
            raise FileExistsError(f"measurement {m.id} already recorded")
        atomic_write(p, json.dumps(m.to_json(), indent=1, default=repr))

    def _load(self, p: Path) -> Measurement:
        mtime = p.stat().st_mtime_ns
        with self._lock:
            hit = self._cache.get(p)
        if hit and hit[0] == mtime:
            return hit[1]
        m = Measurement.from_json(json.loads(p.read_text(encoding="utf-8")))
        with self._lock:
            self._cache[p] = (mtime, m)
        return m

    def all(self, include_sealed: bool = False) -> Iterator[Measurement]:
        dirs = [self.open_dir] + ([self.sealed_dir] if include_sealed else [])
        found = []
        for d in dirs:
            if not d.exists():
                continue
            for p in d.glob("*/*/*.json"):
                found.append(self._load(p))
        found.sort(key=lambda m: (m.started, m.id))
        yield from found

    def declare_same(self, s: SameAs) -> None:
        append_line(self.root / "same_as.jsonl", json.dumps(s.__dict__))

    def same_as(self) -> list[SameAs]:
        p = self.root / "same_as.jsonl"
        if not p.exists():
            return []
        return [SameAs(**json.loads(line)) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    def ensure(self) -> None:
        os.makedirs(self.open_dir, exist_ok=True)
        os.makedirs(self.sealed_dir, exist_ok=True)
