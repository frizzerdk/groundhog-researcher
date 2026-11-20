"""The starter task `groundhog init` writes: a small curve fit with no dependencies."""

from __future__ import annotations

import math
import random
from pathlib import Path

TASK = '''\
"""{name}: a groundhog task. Replace the toy problem with yours.

A task is: the data splits, the context the agent reads, the candidate files,
and a ladder of stages from cheap to expensive. A stage returns readings
(a dict of numbers); its scorer turns the readings into a score, higher is better.
A split marked test=True only measures: its readings never steer the run.

    groundhog backends --check     which agent CLIs work on this machine
    groundhog stage val            rank attempts on the val stage (a run starts on the first stage)
    groundhog loop 5               five agent attempts
    groundhog status               the ranking
    groundhog show #3              one attempt; `show #3 solution.py` prints a file
    groundhog eval #3 --final --through test     the sealed test reading
"""

import csv
import importlib.util
import math
from pathlib import Path

from groundhog.base.task import Data, Output, Split, Stage, StageFailed, Task

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

CONTEXT = """\\
Predict y from x. `data/train.csv` holds 40 noisy points (columns x, y) of an unknown
smooth function on [0, 6].

Write `solution.py` with a function `fit(train)`:
- train: a list of (x, y) pairs of floats.
- Return a callable `predict(x)` that maps one float to one float.

Use only the Python standard library. The score is minus the root mean squared error
on held-out points, so higher is better.
"""


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]


def _solution(candidate):
    spec = importlib.util.spec_from_file_location("solution", candidate / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "fit", None)):
        raise StageFailed("solution.py defines no fit(train)")
    return mod


def _rmse(candidate, ctx, n=0):
    rows = _rows(ctx.split_paths()[0])
    rows = rows[:n] if n else rows
    predict = _solution(candidate).fit(_rows(DATA / "train.csv"))
    errors = [(float(predict(x)) - y) ** 2 for x, y in rows]
    return {"rmse": math.sqrt(sum(errors) / len(errors)), "n": len(rows)}


def smoke(candidate, ctx):
    return _rmse(candidate, ctx, n=5)


def evaluate(candidate, ctx):
    return _rmse(candidate, ctx)


OUT = {"rmse": Output("root mean squared error", "y units"), "n": Output("points", "count")}

task = Task(
    name="{name}",
    context=CONTEXT,
    candidate=["solution.py"],
    data=Data(splits=[
        Split("train", [DATA / "train.csv"], description="40 noisy points"),
        Split("val", [DATA / "val.csv"], description="200 held-out points"),
        Split("test", [DATA / "test.csv"], test=True, description="1,000 held-out points"),
    ], root=DATA),
    stages=[
        Stage("smoke", smoke, split="val", timeout_s=30, outputs=OUT,
              scorer=lambda r: 0.0 if r.get("rmse") is not None else None,
              description="runs end to end on 5 points"),
        Stage("val", evaluate, split="val", timeout_s=60, outputs=OUT,
              scorer=lambda r: -r["rmse"] if r.get("rmse") is not None else None,
              description="200 val points"),
        Stage("test", evaluate, split="test", timeout_s=60, outputs=OUT,
              scorer=lambda r: -r["rmse"] if r.get("rmse") is not None else None,
              description="1,000 test points"),
    ],
    seed_files={"solution.py": (
        "def fit(train):\\n"
        "    mean = sum(y for _, y in train) / len(train)\\n\\n"
        "    def predict(x):\\n"
        "        return mean\\n"
        "    return predict\\n")},
    source=Path(__file__),
)
'''


def write_data(data: Path) -> None:
    """The toy data: y = sin(1.5 x) + 0.3 x, with noise on the training points."""
    data.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    for name, n, noise in (("train", 40, 0.15), ("val", 200, 0.0), ("test", 1000, 0.0)):
        rows = ["x,y"]
        for _ in range(n):
            x = rng.uniform(0.0, 6.0)
            rows.append(f"{x:.4f},{math.sin(1.5 * x) + 0.3 * x + rng.gauss(0.0, noise):.4f}")
        (data / f"{name}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
