"""`slop-code` with the candidate harness copied into Claude's home dir.

SCB writes a fresh Claude home per agent session (it holds only settings.json)
and mounts it at ~/.claude in the container. This wrapper copies the dir named
by $GH_CLAUDE_HOME_TEMPLATE into that home first: CLAUDE.md, skills/, agents/,
commands/, hooks and a settings.json. The template's settings.json is merged
under SCB's, so SCB's auth env and limits always win.

The harness travels in an env var, not in the run config, so `--resume` of a
frozen run still sees the saved config unchanged. The wrapper also registers
the model configs in ./configs/models next to SCB's own.

    GH_CLAUDE_HOME_TEMPLATE=/path/harness python gh_slop.py run --config ...
"""

import json
import os
import shutil
import sys
from pathlib import Path

from slop_code.agent_runner.agents.claude_code import agent as cc
from slop_code.common.llms import ModelCatalog
from slop_code.entrypoints.cli import app

HERE = Path(__file__).resolve().parent

_prepare_mounts = cc.ClaudeCodeAgent._prepare_mounts


def _merge(base: dict, top: dict) -> dict:
    out = dict(base)
    for k, v in top.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def prepare_mounts(self):
    mounts = _prepare_mounts(self)
    src = os.environ.get("GH_CLAUDE_HOME_TEMPLATE")
    if not src:
        return mounts
    home = Path(self._settings_path).parent
    scb = json.loads(self._settings_path.read_text())
    shutil.copytree(src, home, dirs_exist_ok=True)
    own = home / "settings.json"
    mine = json.loads(own.read_text()) if own.exists() else {}
    own.write_text(json.dumps(_merge(mine, scb)))
    for p in home.rglob("*"):
        p.chmod(0o777 if p.is_dir() else 0o666)
    return mounts


cc.ClaudeCodeAgent._prepare_mounts = prepare_mounts
ModelCatalog.ensure_loaded()
ModelCatalog.load_from_directory(HERE / "configs" / "models")

if __name__ == "__main__":
    sys.exit(app())
