import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from groundhog.base.sandbox import SandboxSpec
from groundhog.core.util import run_killable
from groundhog.sandboxes.local import LocalSandbox

# A child that starts a grandchild; both hold stdout open for 30 s.
SPAWNS = ("import subprocess, sys, time; "
          "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
          "print('up', flush=True); time.sleep(30)")


def test_run_killable_timeout_kills_grandchildren():
    t0 = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_killable([sys.executable, "-c", SPAWNS], 2, text=True)
    assert time.monotonic() - t0 < 15


def alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_children_die_with_their_runner(tmp_path):
    # The runner starts a sandboxed child (which starts a grandchild), then dies hard.
    pidfile = tmp_path / "pid"
    grand = (f"import os, time; f = open({str(pidfile)!r}, 'w'); f.write(str(os.getpid())); f.close(); "
             "time.sleep(60)")
    child = f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {grand!r}]); time.sleep(60)"
    runner = ("import os, sys, time; from pathlib import Path\n"
              "from groundhog.base.sandbox import SandboxSpec\n"
              "from groundhog.sandboxes.local import LocalSandbox\n"
              f"LocalSandbox().start(SandboxSpec(cmd=[sys.executable, '-c', {child!r}], workdir=Path({str(tmp_path)!r})))\n"
              f"while not os.path.getsize({str(pidfile)!r}) if os.path.exists({str(pidfile)!r}) else True: time.sleep(0.1)\n"
              "os._exit(1)\n")
    subprocess.run([sys.executable, "-c", runner], timeout=30)
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 15
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.5)
    assert not alive(pid)


# The child starts a detached grandchild (own session / process group, no console)
# and exits at once, as an agent's `(server &)` does. A tree kill cannot find it.
def detaches(pidfile: Path) -> str:
    grand = (f"import os, time; f = open({str(pidfile)!r}, 'w'); f.write(str(os.getpid())); f.close(); "
             "time.sleep(60)")
    flags = ("creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP"
             if sys.platform == "win32" else "start_new_session=True")
    return (f"import subprocess, sys, os, time; subprocess.Popen([sys.executable, '-c', {grand!r}], "
            f"stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, {flags}); "
            f"[time.sleep(0.1) for _ in range(100) if not os.path.exists({str(pidfile)!r})]")


def gone(pid: int) -> bool:
    deadline = time.monotonic() + 10
    while alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    return not alive(pid)


def test_run_killable_end_kills_detached_grandchildren(tmp_path):
    pidfile = tmp_path / "pid"
    run_killable([sys.executable, "-c", detaches(pidfile)], 30, text=True)
    assert gone(int(pidfile.read_text()))


def test_sandbox_end_kills_detached_grandchildren(tmp_path):
    pidfile = tmp_path / "pid"
    proc = LocalSandbox().start(SandboxSpec(cmd=[sys.executable, "-c", detaches(pidfile)], workdir=tmp_path))
    list(proc.stdout)
    proc.wait()
    assert gone(int(pidfile.read_text()))


def test_sandbox_timeout_releases_stdout(tmp_path):
    t0 = time.monotonic()
    proc = LocalSandbox().start(SandboxSpec(cmd=[sys.executable, "-c", SPAWNS], workdir=tmp_path,
                                            timeout_s=2))
    lines = [line.strip() for line in proc.stdout]
    proc.wait()
    assert lines == ["up"]
    assert proc.timed_out
    assert time.monotonic() - t0 < 15


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS has no memory cap")
def test_memory_cap_holds_for_grandchildren():
    alloc = ("try:\n    b = bytearray(1500 << 20)\n    print('ok')\n"
             "except MemoryError:\n    print('MemoryError')")
    grand = ("import subprocess, sys; "
             f"print(subprocess.run([sys.executable, '-c', {alloc!r}], capture_output=True, text=True).stdout)")
    r = run_killable([sys.executable, "-c", grand], 60, memory_mb=1024, text=True)
    assert r.stdout.strip() == "MemoryError"
