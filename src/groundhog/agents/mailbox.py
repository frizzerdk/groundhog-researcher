"""Tool calls through a shared folder: no network, so it works in any sandbox.

The agent runs `python <bin>/gh.py <tool> [args...]`. The client writes a
request file and waits for the answer file; the referee's mailbox thread runs
the tool host-side and writes the answer. Only the tools in the spec exist.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Mapping, Sequence

from groundhog.base.agent import AgentTool

CLIENT = r'''#!/usr/bin/env python3
"""groundhog tool client. Usage: python gh.py <tool> [args...]   (python gh.py help)"""
import json, os, sys, time, uuid
BOX = %(box)r
TOOLS = %(tools)r
def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("help", "-h", "--help"):
        print("tools:")
        for name, usage in TOOLS.items():
            print(f"  python gh.py {usage}")
        return 0
    rid = uuid.uuid4().hex
    req = {"id": rid, "tool": sys.argv[1], "args": sys.argv[2:]}
    tmp = os.path.join(BOX, f".req-{rid}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(req, f)
    os.replace(tmp, os.path.join(BOX, f"req-{rid}.json"))
    resp = os.path.join(BOX, f"resp-{rid}.json")
    t0 = time.time()
    while not os.path.exists(resp):
        if time.time() - t0 > %(timeout)s:
            print("tool call timed out", file=sys.stderr)
            return 3
        time.sleep(0.2)
    with open(resp, encoding="utf-8") as f:
        out = json.load(f)
    os.remove(resp)
    sys.stdout.write(out.get("text", ""))
    if not out.get("text", "").endswith("\n"):
        sys.stdout.write("\n")
    return 0 if out.get("ok") else 1
if __name__ == "__main__":
    sys.exit(main())
'''


class Mailbox:
    def __init__(self, root: Path, tools: Sequence[AgentTool], timeout_s: float = 7200,
                 on_call=None):
        self.root = Path(root)
        self.box = self.root / "box"
        self.bin = self.root / "bin"
        self.tools: Mapping[str, AgentTool] = {t.name: t for t in tools}
        self.timeout_s = timeout_s
        self.on_call = on_call
        self._stop = threading.Event()
        self._thread = None

    @property
    def client(self) -> Path:
        return self.bin / "gh.py"

    def command(self) -> str:
        return f'"{Path(sys.executable).as_posix()}" "{self.client.as_posix()}"'

    def __enter__(self) -> "Mailbox":
        self.box.mkdir(parents=True, exist_ok=True)
        self.bin.mkdir(parents=True, exist_ok=True)
        usages = {n: t.usage or n for n, t in self.tools.items()}
        self.client.write_text(CLIENT % {"box": str(self.box), "tools": usages,
                                         "timeout": self.timeout_s}, encoding="utf-8")
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _serve(self) -> None:
        while not self._stop.is_set():
            for req in sorted(self.box.glob("req-*.json")):
                self._handle(req)
            self._stop.wait(0.2)

    def _handle(self, req_path: Path) -> None:
        try:
            req = json.loads(req_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        req_path.unlink(missing_ok=True)
        tool = self.tools.get(req.get("tool", ""))
        args = [str(a) for a in req.get("args", [])]
        t0 = time.monotonic()
        if tool is None:
            out = {"ok": False, "text": f"unknown tool {req.get('tool')!r}; tools: {sorted(self.tools)}"}
        else:
            try:
                out = {"ok": True, "text": str(tool.fn(args))}
            except Exception as e:
                out = {"ok": False, "text": f"{type(e).__name__}: {e}"}
        if self.on_call:
            try:
                self.on_call(req.get("tool"), args, out, time.monotonic() - t0)
            except Exception:
                pass
        rid = req.get("id") or uuid.uuid4().hex
        tmp = self.box / f".resp-{rid}.tmp"
        tmp.write_text(json.dumps(out), encoding="utf-8")
        os.replace(tmp, self.box / f"resp-{rid}.json")

    def docs(self) -> str:
        lines = [f"Run tools with your shell: {self.command()} <tool> [args]",
                 "A tool call can take many minutes: give that shell call your longest timeout."]
        for t in self.tools.values():
            lines.append(f"- {t.usage or t.name}: {t.description}")
        return "\n".join(lines)
