import subprocess
import sys
import time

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


def test_sandbox_timeout_releases_stdout(tmp_path):
    t0 = time.monotonic()
    proc = LocalSandbox().start(SandboxSpec(cmd=[sys.executable, "-c", SPAWNS], workdir=tmp_path,
                                            timeout_s=2))
    lines = [line.strip() for line in proc.stdout]
    proc.wait()
    assert lines == ["up"]
    assert proc.timed_out
    assert time.monotonic() - t0 < 15
