"""The local process: no isolation of its own. Backends add their CLI's permission rules."""

from __future__ import annotations

import os
import subprocess
import threading
from typing import IO, Optional

from groundhog.base.sandbox import Sandbox, SandboxProcess, SandboxSpec
from groundhog.core.util import ProcessScope, bind_to_parent, group_kwargs, kill_tree, limit_memory


class _Proc(SandboxProcess):
    def __init__(self, p: subprocess.Popen, spec: SandboxSpec, scope: ProcessScope):
        self._p = p
        self._scope = scope
        self.stdout: IO[str] = p.stdout
        self.timed_out = False
        self._err: list[str] = []
        threading.Thread(target=lambda: self._err.extend(p.stderr), daemon=True).start()
        if spec.stdin:
            threading.Thread(target=self._feed, args=(spec.stdin,), daemon=True).start()
        else:
            p.stdin.close()
        if spec.timeout_s:
            self._timer = threading.Timer(spec.timeout_s, self._timeout)
            self._timer.daemon = True
            self._timer.start()

    def _feed(self, text: str) -> None:
        try:
            self._p.stdin.write(text)
            self._p.stdin.close()
        except OSError:
            pass

    def _timeout(self) -> None:
        self.timed_out = True
        self.kill()

    def wait(self) -> int:
        rc = self._p.wait()
        if getattr(self, "_timer", None):
            self._timer.cancel()
        self._scope.close()
        return rc

    def stderr_text(self) -> str:
        return "".join(self._err)

    def kill(self) -> None:
        if self._p.poll() is None:
            kill_tree(self._p)
        self._scope.close()


class LocalSandbox(Sandbox):
    """memory_mb caps what the process and its children may commit (see limit_memory)."""

    name = "local"
    enforced = False

    def __init__(self, memory_mb: Optional[int] = None):
        self.memory_mb = memory_mb

    def start(self, spec: SandboxSpec) -> SandboxProcess:
        scope = ProcessScope()
        p = subprocess.Popen(
            list(spec.cmd), cwd=str(spec.workdir), env=scope.env({**os.environ, **spec.env}),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1, **group_kwargs())
        limit_memory(p, self.memory_mb)
        bind_to_parent(p)
        return _Proc(p, spec, scope)
