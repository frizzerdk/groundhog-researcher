"""Git-first attempt history.

An attempt is a commit in a bare repository; its git parent is the attempt it
built on. `refs/attempts/<seq>` keeps every attempt reachable and gives it a
display number; trunks and best stay derived. An attempt that came from another
PC (core/sync.py) is at `refs/attempts/<pc>/<seq>`, so two attempts can have the
same number; the id tells them apart. Workspaces are plain directories
with no `.git`, so nothing inside a workspace can touch the record. Commits are
built with plumbing (hash-object, a private index, write-tree, commit-tree).

Commit tree:
    <candidate and artifact files>
    .attempt/meta.json      how it was made (status, producer, direction, ...)
    .attempt/log.jsonl      the attempt log
    .attempt/blobs.json     large files kept out of git: path -> sha256
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterator, Optional, Sequence

from groundhog.base.history import Attempt, AttemptHistory, Commit
from groundhog.core.util import atomic_write, file_lock, now_iso

RECORD_DIR = ".attempt"
DEFAULT_IDENTITY = "groundhog <groundhog@localhost>"


class GitError(RuntimeError):
    pass


def _rmtree(path: Path) -> None:
    def onerror(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    for wait in (0.5, 1, 2, 4, None):
        if not Path(path).exists():
            return
        try:
            shutil.rmtree(path, onerror=onerror)
            return
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


class GitHistory(AttemptHistory):
    def __init__(self, root: Path, max_git_bytes: int = 5_000_000):
        self.root = Path(root)
        self.git_dir = self.root / "history.git"
        self.work_dir = self.root / "work"
        self.blob_dir = self.root / "blobs"
        self.max_git_bytes = max_git_bytes
        self._meta: dict[str, Attempt] = {}
        self._identity: Optional[str] = None
        self._lock = threading.Lock()
        if not (self.git_dir / "HEAD").exists():
            self._init()

    def _init(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "--bare", "-q", str(self.git_dir)], check=True)
        for k, v in (("core.autocrlf", "false"), ("core.safecrlf", "false"), ("gc.auto", "0")):
            self._git("config", k, v)

    def identity(self, value: Optional[str] = None) -> str:
        """The author of the run's commits on this PC, as "Name <mail>". Give a value
        to set it; "" goes back to the default. A server with a rule on the author's
        address can need the user's own."""
        p = self.root / "identity"
        if value is not None:
            self._identity = None
            if not value:
                p.unlink(missing_ok=True)
            elif not re.fullmatch(r"[^<>\n]+ <[^<>\s]+>", value):
                raise ValueError(f'identity must be "Name <mail>", not {value!r}')
            else:
                atomic_write(p, value + "\n")
        if self._identity is None:
            self._identity = p.read_text(encoding="utf-8").strip() if p.exists() else DEFAULT_IDENTITY
        return self._identity

    def _git(self, *args: str, input: Optional[bytes] = None, env: Optional[dict] = None,
             cwd: Optional[Path] = None) -> bytes:
        name, email = self.identity()[:-1].rsplit(" <", 1)
        who = {"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email,
               "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email}
        full_env = {**os.environ, **who, "GIT_DIR": str(self.git_dir), **(env or {})}
        full_env.pop("GIT_WORK_TREE", None)
        r = subprocess.run(["git", *args], input=input, capture_output=True, env=full_env,
                           cwd=str(cwd) if cwd else None)
        if r.returncode != 0:
            raise GitError(f"git {' '.join(args)}: {r.stderr.decode(errors='replace').strip()}")
        return r.stdout

    # -- workspaces ---------------------------------------------------------

    def open_workspace(self, parent: Optional[str], label: str) -> Path:
        ws = self.work_dir / label
        if ws.exists():
            raise FileExistsError(f"workspace {label} already open")
        ws.mkdir(parents=True)
        if parent:
            self.materialize(parent, ws)
        return ws

    def discard_workspace(self, workspace: Path) -> None:
        _rmtree(workspace)

    def open_workspaces(self) -> list[Path]:
        return sorted(p for p in self.work_dir.glob("*") if p.is_dir()) if self.work_dir.exists() else []

    # -- commit -------------------------------------------------------------

    def commit(self, workspace: Path, parent: Optional[str], commit: Commit,
               files: Sequence[Path]) -> Attempt:
        workspace = Path(workspace)
        rels = sorted({Path(f).as_posix() for f in files})
        small, blobs = [], {}
        for rel in rels:
            p = workspace / rel
            if p.stat().st_size > self.max_git_bytes and not rel.startswith(RECORD_DIR + "/"):
                blobs[rel] = self._store_blob(p)
            else:
                small.append(rel)
        created = now_iso()
        meta = {
            "name": commit.name, "status": commit.status, "producer": commit.producer,
            "parent": parent, "created": created, "core_direction": commit.core_direction,
            "failure": commit.failure, "flags": list(commit.flags), "cost_usd": commit.cost_usd,
            "meta": dict(commit.meta),
        }
        record = workspace / RECORD_DIR
        record.mkdir(exist_ok=True)
        (record / "meta.json").write_text(json.dumps(meta, indent=1, default=repr), encoding="utf-8")
        extra = [f"{RECORD_DIR}/meta.json"]
        if blobs:
            (record / "blobs.json").write_text(json.dumps(blobs, indent=1), encoding="utf-8")
            extra.append(f"{RECORD_DIR}/blobs.json")
        paths = sorted(set(small) | set(extra))

        shas = self._git("hash-object", "-w", "--no-filters", "--stdin-paths",
                         input="\n".join(paths).encode() + b"\n", cwd=workspace).decode().split()
        with tempfile.TemporaryDirectory() as td:
            index_env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
            info = "".join(f"100644 {sha}\t{path}\n" for sha, path in zip(shas, paths, strict=True))
            self._git("update-index", "--add", "--index-info", input=info.encode(), env=index_env)
            tree = self._git("write-tree", env=index_env).decode().strip()
        msg = f"{commit.name}\n\nproducer: {commit.producer}\nstatus: {commit.status}\n"
        args = ["commit-tree", tree, "-m", msg]
        if parent:
            args += ["-p", parent]
        sha = self._git(*args).decode().strip()
        with file_lock(self.root / "locks" / "seq.lock"):
            seq = self._max_seq() + 1
            self._git("update-ref", f"refs/attempts/{seq}", sha, "")
        return self._attempt_from(sha, seq, meta)

    def _store_blob(self, p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        dest = self.blob_dir / digest[:2] / digest
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
        return digest

    # -- read ---------------------------------------------------------------

    def _refs(self) -> list[tuple[int, str]]:
        out = self._git("for-each-ref", "--format=%(refname) %(objectname)", "refs/attempts/").decode()
        local, synced = {}, {}
        for line in out.splitlines():
            name, sha = line.split()
            (local if name.count("/") == 2 else synced)[sha] = int(name.rsplit("/", 1)[1])
        return sorted((seq, sha) for sha, seq in {**synced, **local}.items())

    def _max_seq(self) -> int:
        refs = self._refs()
        return refs[-1][0] if refs else 0

    def _attempt_from(self, sha: str, seq: int, meta: dict) -> Attempt:
        a = Attempt(
            id=sha, seq=seq, parent=meta.get("parent"), name=meta.get("name", ""),
            status=meta.get("status", ""), producer=meta.get("producer", ""),
            created=meta.get("created", ""), core_direction=meta.get("core_direction", ""),
            failure=meta.get("failure", ""), flags=tuple(meta.get("flags", ())),
            cost_usd=float(meta.get("cost_usd", 0.0)), meta=meta.get("meta", {}),
        )
        with self._lock:
            self._meta[sha] = a
        return a

    def _batch(self, specs: Sequence[str]) -> list[Optional[bytes]]:
        if not specs:
            return []
        raw = self._git("cat-file", "--batch", input=("\n".join(specs) + "\n").encode())
        out, i = [], 0
        for _ in specs:
            nl = raw.index(b"\n", i)
            header = raw[i:nl].decode()
            i = nl + 1
            if header.endswith("missing"):
                out.append(None)
                continue
            size = int(header.split()[2])
            out.append(raw[i:i + size])
            i += size + 1
        return out

    def __iter__(self) -> Iterator[Attempt]:
        refs = self._refs()
        with self._lock:
            todo = [(seq, sha) for seq, sha in refs if sha not in self._meta]
        if todo:
            blobs = self._batch([f"{sha}:{RECORD_DIR}/meta.json" for _, sha in todo])
            for (seq, sha), blob in zip(todo, blobs, strict=True):
                self._attempt_from(sha, seq, json.loads(blob) if blob else {})
        with self._lock:
            return iter([self._meta[sha] for _, sha in refs])

    def get(self, ref: str) -> Attempt:
        ref = str(ref).strip()
        with self._lock:
            if ref in self._meta:
                return self._meta[ref]
        attempts = list(self)
        if ref.lstrip("#").isdigit():
            seq = int(ref.lstrip("#"))
            numbered = [a for a in attempts if a.seq == seq]
            if len(numbered) == 1:
                return numbered[0]
            if numbered:
                raise KeyError(f"#{seq} is {len(numbered)} attempts, made on different PCs; "
                               f"use an id: {', '.join(a.id[:10] for a in numbered)}")
            if ref.startswith("#"):
                raise KeyError(f"no attempt #{seq}")
        hits = [a for a in attempts if a.id.startswith(ref)]
        if len(hits) != 1:
            raise KeyError(f"attempt {ref!r}: {len(hits)} matches")
        return hits[0]

    def _tree(self, attempt: str) -> list[tuple[str, str]]:
        raw = self._git("ls-tree", "-r", "-z", "--full-tree", attempt)
        out = []
        for entry in raw.split(b"\0"):
            if not entry:
                continue
            head, path = entry.split(b"\t", 1)
            out.append((head.split()[2].decode(), path.decode()))
        return out

    def files(self, attempt: str) -> list[str]:
        attempt = self.get(attempt).id
        names = [p for _, p in self._tree(attempt)]
        blobs = self._blob_map(attempt)
        return sorted(set(names) | set(blobs))

    def _blob_map(self, attempt: str) -> dict:
        raw = self._batch([f"{attempt}:{RECORD_DIR}/blobs.json"])[0]
        return json.loads(raw) if raw else {}

    def read(self, attempt: str, path: str) -> bytes:
        attempt = self.get(attempt).id
        blobs = self._blob_map(attempt)
        if path in blobs:
            return (self.blob_dir / blobs[path][:2] / blobs[path]).read_bytes()
        raw = self._batch([f"{attempt}:{path}"])[0]
        if raw is None:
            raise FileNotFoundError(f"{path} not in attempt {attempt[:10]}")
        return raw

    def materialize(self, attempt: str, dest: Path, include_record: bool = False) -> Path:
        attempt = self.get(attempt).id
        dest = Path(dest)
        entries = [(sha, p) for sha, p in self._tree(attempt)
                   if include_record or not p.startswith(RECORD_DIR + "/")]
        for (_, path), blob in zip(entries, self._batch([sha for sha, _ in entries]), strict=True):
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob or b"")
        for path, digest in self._blob_map(attempt).items():
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.blob_dir / digest[:2] / digest, target)
        return dest
