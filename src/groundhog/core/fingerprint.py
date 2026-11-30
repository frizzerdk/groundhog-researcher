"""Fingerprints for each measurement protocol part."""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

from groundhog.base.measurement import Protocol
from groundhog.base.task import Data, Stage

_FILE_CACHE: dict[tuple, str] = {}


def _h(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, default=repr, separators=(",", ":")).encode()


def file_hash(path: Path) -> str:
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key in _FILE_CACHE:
        return _FILE_CACHE[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    # A rewrite of the same size within one mtime tick keeps the key, so a
    # file changed in the last moments is not cached (git's "racily clean" rule).
    if time.time_ns() - st.st_mtime_ns > 2_000_000_000:
        _FILE_CACHE[key] = h.hexdigest()[:16]
    return h.hexdigest()[:16]


def paths_hash(paths: Iterable[Path]) -> str:
    parts = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for f in sorted(x for x in p.rglob("*") if x.is_file()):
                parts.append((f.relative_to(p).as_posix(), file_hash(f)))
        elif p.exists():
            parts.append((p.name, file_hash(p)))
        else:
            parts.append((p.name, "missing"))
    return _h(canonical(parts))


def _code_names(code) -> set:
    names = set(code.co_names)
    for c in code.co_consts:
        if inspect.iscode(c):
            names |= _code_names(c)
    return names


def function_closure_source(fn) -> list[str]:
    """Source of `fn` and of every same-module function or class it reaches by name.

    Hashing the reachable source, not the whole module, keeps run settings in a
    one-file task from changing the evaluator fingerprint.
    """
    fn = inspect.unwrap(fn)
    module = getattr(fn, "__module__", None)
    seen, out, todo = set(), [], [fn]
    while todo:
        obj = todo.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        try:
            out.append(inspect.getsource(obj).replace("\r\n", "\n"))
        except (TypeError, OSError):
            out.append(repr(obj))
            continue
        codes = []
        if inspect.isfunction(obj):
            codes.append(obj.__code__)
            glb = obj.__globals__
        elif inspect.isclass(obj):
            codes += [m.__code__ for m in vars(obj).values() if inspect.isfunction(m)]
            glb = vars(sys.modules.get(obj.__module__)) if obj.__module__ in sys.modules else {}
        else:
            continue
        for code in codes:
            for name in _code_names(code):
                ref = glb.get(name)
                if (inspect.isfunction(ref) or inspect.isclass(ref)) and ref.__module__ == module:
                    todo.append(ref)
    return sorted(out)


def evaluator_fingerprint(stage: Stage) -> str:
    """The stage function and its same-module helpers, plus declared helper files."""
    return _h(canonical([function_closure_source(stage.fn), paths_hash(stage.helpers)]))


def libs_fingerprint(stage: Stage) -> tuple[str, dict]:
    versions = {"python": platform.python_version()}
    for lib in stage.libs:
        try:
            versions[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            versions[lib] = "absent"
    return _h(canonical(versions)), versions


def protocol_for(stage: Stage, data: Data) -> tuple[Protocol, dict]:
    split_paths = data.split(stage.split).paths if stage.split else ()
    libs_fp, versions = libs_fingerprint(stage)
    proto = Protocol(
        stage=stage.name,
        evaluator=evaluator_fingerprint(stage),
        settings=_h(canonical(dict(stage.settings))),
        data=_h(canonical([stage.split, paths_hash(split_paths)])),
        libs=libs_fp,
    )
    return proto, {"libs": versions, "settings": dict(stage.settings), "split": stage.split}


@functools.lru_cache(maxsize=1)
def _hardware() -> dict:
    cpu = platform.processor()
    info = Path("/proc/cpuinfo")
    if info.exists():
        names = [line.split(":", 1)[1].strip() for line in info.read_text(errors="replace").splitlines()
                 if line.startswith("model name")]
        cpu = names[0] if names else cpu
    gpu = ""
    if shutil.which("nvidia-smi"):
        try:
            gpu = ", ".join(subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=10).stdout.split("\n")).strip(", ")
        except (OSError, subprocess.SubprocessError):
            gpu = ""
    out = {"host": platform.node(), "os": sys.platform, "machine": platform.machine(),
           "cpu": cpu, "cores": str(os.cpu_count() or 0), "gpu": gpu}
    out["id"] = _h(canonical(out))[:8]
    return out


def machine() -> dict:
    """The hardware a measurement was taken on. `id` is the same on every run of one PC."""
    return dict(_hardware())
