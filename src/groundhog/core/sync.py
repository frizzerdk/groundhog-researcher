"""Sync a run's record with a git remote, so the run can continue on another PC.

The record repo is the run's own bare repo (`.groundhog/history.git`). On the remote it holds:
    refs/attempts/<pc>/<seq>   every attempt, under the name of the PC that made it
    refs/heads/record          measurements/open, same_as, learnings, run.json
    refs/heads/sealed          measurements/sealed (test readings), optional

Nothing here can conflict by design. Attempts never change. A measurement is a new file
with its own name. The event files (learnings, anchors, same_as) only grow, so two copies
merge as the union of their lines. `sync` is: fetch, merge into the local files, push.

Not synced: open workspaces, and attempt files kept out of git for their size (`blobs/`).
"""

from __future__ import annotations

import json
import re
import tempfile
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from groundhog.core.fingerprint import machine
from groundhog.core.githistory import GitError
from groundhog.core.util import atomic_write, file_lock

if TYPE_CHECKING:
    from groundhog.core.run import Run

REMOTE = "origin"
RECORD, SEALED = "record", "sealed"
EVENT_FILES = ("measurements/same_as.jsonl", "learnings/anchors.jsonl", "learnings/derived.jsonl")
NO_PROMPT = {"GIT_TERMINAL_PROMPT": "0"}


class SyncError(RuntimeError):
    pass


class Sync:
    def __init__(self, run: "Run"):
        self.run = run
        self.root = run.root
        self.git = run.history._git

    def remote(self, url: Optional[str] = None) -> Optional[str]:
        """Show the record remote, or set it."""
        if url:
            try:
                self.git("remote", "set-url", REMOTE, url)
            except GitError:
                self.git("remote", "add", REMOTE, url)
        try:
            return self.git("remote", "get-url", REMOTE).decode().strip()
        except GitError:
            return None

    def pc(self) -> str:
        """This copy's name in the remote's attempt refs. Made once, then kept."""
        p = self.root / "pc"
        if not p.exists():
            host = re.sub(r"[^a-z0-9]+", "-", machine()["host"].lower()).strip("-")[:16] or "pc"
            atomic_write(p, f"pc-{host}-{uuid.uuid4().hex[:4]}\n")
        return p.read_text(encoding="utf-8").strip()

    def sync(self, sealed: bool = True) -> dict:
        if not self.remote():
            raise SyncError("no record remote; set one with `groundhog remote <url>`")
        with file_lock(self.root / "locks" / "sync.lock", timeout_s=600, stale_s=3600):
            before = {sha for _, sha in self.run.history._refs()}
            report = {"measurements": 0, "events": 0, "stage": None}
            for round_ in range(4):
                there = self._ls_remote()
                self._fetch(there)
                try:
                    report["pushed"] = self._push_attempts(there)
                    for branch in (RECORD, SEALED) if sealed else (RECORD,):
                        got = self._merge(branch, there.get(f"refs/heads/{branch}"))
                        report["measurements"] += got["measurements"]
                        report["events"] += got["events"]
                        report["stage"] = report["stage"] or got["stage"]
                        self._push_branch(branch, there.get(f"refs/heads/{branch}"))
                    break
                except GitError as e:
                    if round_ == 3 or "fetch first" not in str(e) and "non-fast-forward" not in str(e):
                        raise SyncError(str(e)) from e
            report["fetched"] = len({sha for _, sha in self.run.history._refs()} - before)
            return report

    # -- remote -------------------------------------------------------------

    def _ls_remote(self) -> dict:
        try:
            out = self.git("ls-remote", REMOTE, env=NO_PROMPT).decode()
        except GitError as e:
            raise SyncError(f"cannot reach the record remote: {e}") from e
        return {ref: sha for sha, ref in (line.split("\t") for line in out.splitlines() if "\t" in line)}

    def _fetch(self, there: dict) -> None:
        specs = [f"+refs/heads/{b}:refs/sync/{b}" for b in (RECORD, SEALED) if f"refs/heads/{b}" in there]
        if any(r.startswith("refs/attempts/") for r in there):
            specs.append("+refs/attempts/*:refs/attempts/*")
        if specs:
            self.git("fetch", "--no-tags", "-q", REMOTE, *specs, env=NO_PROMPT)

    def _push_attempts(self, there: dict) -> int:
        pc = self.pc()
        out = self.git("for-each-ref", "--format=%(refname) %(objectname)", "refs/attempts/").decode()
        specs = []
        for name, sha in (line.split() for line in out.splitlines()):
            if sha not in there.values():
                rest = name[len("refs/attempts/"):]
                specs.append(f"{sha}:refs/attempts/{rest if '/' in rest else f'{pc}/{rest}'}")
        for i in range(0, len(specs), 200):
            self.git("push", "-q", REMOTE, *specs[i:i + 200], env=NO_PROMPT)
        return len(specs)

    # -- the record and sealed branches ---------------------------------------

    def _local_files(self, branch: str) -> list[str]:
        if branch == SEALED:
            return sorted(p.relative_to(self.root).as_posix()
                          for p in (self.root / "measurements" / "sealed").glob("*/*/*.json"))
        files = [p.relative_to(self.root).as_posix()
                 for p in (self.root / "measurements" / "open").glob("*/*/*.json")]
        files += [f for f in (*EVENT_FILES, "run.json") if (self.root / f).exists()]
        return sorted(files)

    def _merge(self, branch: str, tip: Optional[str]) -> dict:
        """Bring what the remote branch has into the local files."""
        got = {"measurements": 0, "events": 0, "stage": None}
        if not tip:
            return got
        paths = self.git("ls-tree", "-r", "--name-only", tip).decode().splitlines()
        blobs = dict(zip(paths, self.run.history._batch([f"{tip}:{p}" for p in paths]), strict=True))
        for path, blob in blobs.items():
            local = self.root / path
            if path.startswith("measurements/") and path.endswith(".json"):
                if not local.exists():
                    atomic_write(local, blob.decode("utf-8"))
                    got["measurements"] += 1
            elif path in EVENT_FILES:
                got["events"] += self._merge_events(local, blob.decode("utf-8"))
            elif path == "run.json":
                got["stage"] = self._raise_stage(json.loads(blob).get("working_stage"))
        return got

    def _merge_events(self, local: Path, theirs: str) -> int:
        """Union of the lines of two files that only grow, in time order."""
        with file_lock(local.with_suffix(local.suffix + ".lock")):
            ours = local.read_text(encoding="utf-8").splitlines() if local.exists() else []
            seen = set(ours)
            new = [line for line in theirs.splitlines() if line.strip() and line not in seen]
            if new:
                merged = sorted(ours + new, key=lambda line: str(json.loads(line).get("at") or ""))
                atomic_write(local, "\n".join(merged) + "\n")
            return len(new)

    def _raise_stage(self, theirs: Optional[str]) -> Optional[str]:
        """The working stage only goes up: take the remote's when it is higher."""
        run = self.run
        names = [s.name for s in run.task.stages]
        if theirs in names and names.index(theirs) > names.index(run.working_stage):
            run.raise_working_stage(theirs)
            return theirs
        return None

    def _push_branch(self, branch: str, tip: Optional[str]) -> None:
        files = self._local_files(branch)
        if not files:
            return
        shas = self.git("hash-object", "-w", "--no-filters", "--stdin-paths",
                        input="\n".join(files).encode() + b"\n", cwd=self.root).decode().split()
        with tempfile.TemporaryDirectory() as td:
            index = {"GIT_INDEX_FILE": str(Path(td) / "index")}
            info = "".join(f"100644 {sha}\t{path}\n" for sha, path in zip(shas, files, strict=True))
            self.git("update-index", "--add", "--index-info", input=info.encode(), env=index)
            tree = self.git("write-tree", env=index).decode().strip()
        if tip and self.git("rev-parse", f"{tip}^{{tree}}").decode().strip() == tree:
            return
        args = ["commit-tree", tree, "-m", f"{branch}: sync from {self.pc()}"] + (["-p", tip] if tip else [])
        commit = self.git(*args, env=self._identity()).decode().strip()
        self.git("push", "-q", REMOTE, f"{commit}:refs/heads/{branch}", env=NO_PROMPT)

    def _identity(self) -> dict:
        """The user's own git identity for the branch commits, when one is set:
        a company server can refuse commits from an address it does not know."""
        try:
            name = self.git("config", "--get", "user.name").decode().strip()
            email = self.git("config", "--get", "user.email").decode().strip()
        except GitError:
            return {}
        return {"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email,
                "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email}
