"""Child-process entry point for one evaluation stage.

    python -m groundhog.core.evalworker <task_file> <attr> <stage> <candidate> <seed> <workdir> <out>
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from groundhog.core.evaluate import InProcessRunner


def load_task(path: str, attr: str):
    # The file's own name: a process pool in the task pickles its functions by
    # module name, and a spawned child imports that name again from sys.path.
    name = Path(path).stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(Path(path).parent))
    spec.loader.exec_module(module)
    return getattr(module, attr)


def main(argv: list[str]) -> int:
    task_file, attr, stage_name, candidate, seed, workdir, out = argv
    task = load_task(task_file, attr)
    if hasattr(task, "task"):
        task = task.task
    stage = task.stage(stage_name)
    res = InProcessRunner().run_stage(task, stage, Path(candidate), int(seed), Path(workdir))
    Path(out).write_text(json.dumps(res, default=repr), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
