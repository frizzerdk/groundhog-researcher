from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

_APPEND_LOCK = threading.Lock()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def append_line(path: Path, line: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _APPEND_LOCK, file_lock(path.with_suffix(path.suffix + ".lock")):
        with open(path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line.rstrip("\n") + "\n")


@contextmanager
def file_lock(path: Path, timeout_s: float = 60.0, stale_s: float = 600.0):
    """Portable cross-process lock: exclusive create of a lock file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > stale_s:
                    path.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"lock {path} held too long")
            time.sleep(0.02)
    try:
        yield
    finally:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def plain(v):
    """Make values JSON-friendly: numpy scalars and arrays become Python values."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if hasattr(v, "tolist"):
        return v.tolist()
    if hasattr(v, "item"):
        return v.item()
    return v


def safe_print(text: str = "") -> None:
    """print that never fails on a console codepage that cannot encode the text."""
    import sys
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(text.encode(enc, errors="replace").decode(enc, errors="replace"), flush=True)


def group_kwargs() -> dict:
    """Popen kwargs that put the child in its own process group, so kill_tree reaches its children."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def kill_tree(p: subprocess.Popen) -> None:
    """Kill a process and everything it started. A child left alive keeps the
    stdout pipe open (readers hang) and, on Windows, locks the workspace."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if p.poll() is None:
        p.kill()


_REAPER = r"""
import os, signal, subprocess, sys, time
parent, child = int(sys.argv[1]), int(sys.argv[2])
if os.name == "nt":
    import ctypes
    k32 = ctypes.WinDLL("kernel32")
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.WaitForMultipleObjects.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.c_int, ctypes.c_ulong]
    hs = [k32.OpenProcess(0x100000, False, pid) for pid in (parent, child)]  # SYNCHRONIZE
    if all(hs) and k32.WaitForMultipleObjects(2, (ctypes.c_void_p * 2)(*hs), False, 0xFFFFFFFF) == 0:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(child)], capture_output=True)
else:
    def alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    while alive(child):
        if os.getppid() != parent:
            try:
                os.killpg(child, signal.SIGKILL)
            except OSError:
                pass
            break
        time.sleep(1)
"""


def bind_to_parent(p: subprocess.Popen) -> None:
    """Start a small reaper that kills p's process tree if this process dies first,
    however it dies. Without it a dead runner leaves its agents running for hours."""
    import sys
    try:
        subprocess.Popen([sys.executable, "-c", _REAPER, str(os.getpid()), str(p.pid)],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         **group_kwargs())
    except OSError:
        pass


_SCOPE_VAR = "GROUNDHOG_PROC_SCOPE"


class ProcessScope:
    """Everything a child starts, also a detached server whose parent has exited, so
    close() can kill it all. A tree kill misses those: an agent's `(server &)` outlives
    the agent, and on Windows Git Bash and the Store python leave any job object.
    So the child's environment carries a tag, and close() kills every process that has it."""

    def __init__(self):
        self.tag = uuid.uuid4().hex

    def env(self, env: Optional[dict] = None) -> dict:
        env = dict(os.environ if env is None else env)
        env[_SCOPE_VAR] = f"{env.get(_SCOPE_VAR, '')}:{self.tag}"
        return env

    def close(self) -> None:
        if os.name == "nt":
            _kill_tagged_nt(self.tag)
            return
        mark = self.tag.encode()
        proc = Path("/proc")
        if not proc.is_dir():
            return
        for d in proc.iterdir():
            if not d.name.isdigit():
                continue
            try:
                if mark in (d / "environ").read_bytes():
                    os.kill(int(d.name), signal.SIGKILL)
            except OSError:
                pass


def _kill_tagged_nt(tag: str) -> None:
    """Read each process's environment block from its PEB (x64 layout) and
    terminate the ones that carry tag. Processes we may not open are not ours."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.POINTER(ctypes.c_size_t)]
    k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    ntdll.NtQueryInformationProcess.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.ULONG,
                                                ctypes.c_void_p]

    def read(h, addr: int, n: int) -> bytes:
        buf, got = ctypes.create_string_buffer(n), ctypes.c_size_t()
        if not k32.ReadProcessMemory(h, addr, buf, n, ctypes.byref(got)):
            raise OSError
        return buf.raw[:got.value]

    def ptr(h, addr: int) -> int:
        return int.from_bytes(read(h, addr, 8), "little")

    pids = (wintypes.DWORD * 8192)()
    used = wintypes.DWORD()
    if not k32.K32EnumProcesses(pids, ctypes.sizeof(pids), ctypes.byref(used)):
        return
    mark = tag.encode("utf-16-le")
    me = os.getpid()
    for pid in pids[:used.value // ctypes.sizeof(wintypes.DWORD)]:
        if pid in (0, 4, me):
            continue
        # PROCESS_TERMINATE | VM_READ | QUERY_INFORMATION
        h = k32.OpenProcess(0x0411, False, pid)
        if not h:
            continue
        try:
            pbi = (ctypes.c_byte * 48)()
            if ntdll.NtQueryInformationProcess(h, 0, pbi, 48, None) != 0:
                continue
            params = ptr(h, int.from_bytes(bytes(pbi)[8:16], "little") + 0x20)
            env, size = ptr(h, params + 0x80), ptr(h, params + 0x3F0)
            if mark in read(h, env, min(size, 1 << 20)):
                k32.TerminateProcess(h, 1)
        except OSError:
            pass
        finally:
            k32.CloseHandle(h)


def run_killable(cmd: list, timeout: Optional[float], input=None, **kw) -> subprocess.CompletedProcess:
    """subprocess.run with capture. At the end, or on timeout, everything the command
    started dies with it."""
    scope = ProcessScope()
    kw["env"] = scope.env(kw.get("env"))
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE if input is not None else None, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, **group_kwargs(), **kw)
    bind_to_parent(p)
    try:
        out, err = p.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(p)
        p.communicate()
        raise
    finally:
        scope.close()
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)
