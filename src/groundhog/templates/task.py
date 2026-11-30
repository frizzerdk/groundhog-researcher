"""MNIST with 50 labeled images: the groundhog starter task.

How good can a digit classifier become when it has only 5 examples of each digit?
The seed solution is a nearest-neighbour lookup. Every attempt tries to beat the best so far.

A task has four parts. Each one is marked below; replace them with your problem.
  1. CONTEXT     what the agent reads: the goal, the interface, the rules
  2. the data    splits; a split with test=True only measures, it never guides
  3. the stages  the evaluation ladder, cheap first; a stage returns readings (raw numbers)
  4. the seed    a first solution that runs and is easy to beat
"""

import importlib.util
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import sklearn  # noqa: F401
except ImportError:
    raise SystemExit("This task needs numpy and scikit-learn in groundhog's environment:\n"
                     "  uv tool install groundhog-researcher --with numpy --with scikit-learn --force")

from groundhog import Data, Output, Split, Stage, StageFailed, Task

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PER_DIGIT = 5

# -- 1. the context ----------------------------------------------------------

CONTEXT = """\
Classify handwritten digits (MNIST, 28x28 grayscale, flattened to 784 values in [0, 1])
from only 50 labeled training images: 5 per digit.

Write `solution.py` with a function `run(train_data, time_limit)`:
- train_data: (X_train, y_train); X_train has shape (50, 784), y_train has shape (50,), labels 0-9.
- time_limit: the seconds you may use to prepare (5 on the working stage, 20 on the test stage).
- Return a callable `predict(X)` that maps an (N, 784) array to N integer labels.

Rules: CPU only. Imports: numpy, scikit-learn and the Python standard library.
No downloads and no other data. Do not fit on the inputs given to predict.
The score is the accuracy on held-out images; higher is better.
"""

# -- 2. the data -------------------------------------------------------------


def prepare() -> None:
    """Download MNIST once (about 15 MB) and write the three splits. The files are
    the same bytes on every PC, so readings from two PCs can be compared."""
    from sklearn.datasets import fetch_openml
    print("downloading MNIST (once) ...", file=sys.stderr)
    X, y = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff", return_X_y=True)
    rows = np.column_stack([X.astype(np.uint8), y.astype(np.uint8)])
    train = np.concatenate([np.flatnonzero(rows[:50000, 784] == d)[:PER_DIGIT] for d in range(10)])
    val = np.random.RandomState(0).choice(np.arange(50000, 60000), 2000, replace=False)
    DATA.mkdir(exist_ok=True)
    np.save(DATA / "train.npy", rows[train])
    np.save(DATA / "val.npy", rows[val])
    np.save(DATA / "test.npy", rows[60000:])


if not (DATA / "test.npy").exists():
    prepare()

DATA_SPLITS = Data(splits=[
    Split("train", [DATA / "train.npy"], description="5 labeled images per digit"),
    Split("val", [DATA / "val.npy"], description="2,000 held-out images"),
    Split("test", [DATA / "test.npy"], test=True, description="the official 10,000 test images"),
], root=DATA)

# -- 3. the stages -----------------------------------------------------------


def _load(path: Path):
    """One row per image: 784 pixel values (0-255), then the label."""
    rows = np.load(path)
    return rows[:, :784].astype(np.float32) / 255.0, rows[:, 784].astype(int)


def _solution(candidate: Path):
    spec = importlib.util.spec_from_file_location("solution", candidate / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "run", None)):
        raise StageFailed("solution.py defines no run(train_data, time_limit)")
    return mod


def accuracy(candidate: Path, ctx):
    """Measure the files in `candidate` on the stage's split. Return readings, not a score."""
    X, y = _load(ctx.split_paths()[0])
    n = ctx.settings.get("images")
    if n:
        X, y = X[:n], y[:n]
    limit = float(ctx.settings["time_limit"])
    t0 = time.time()
    predict = _solution(candidate).run(_load(DATA / "train.npy"), limit)
    fit_s = time.time() - t0
    if fit_s > 2 * limit:
        raise StageFailed(f"run() took {fit_s:.0f} s; the limit is {limit:.0f} s")
    pred = np.asarray(predict(X)).astype(int).reshape(-1)
    if pred.shape != y.shape:
        raise StageFailed(f"predict returned shape {pred.shape}, expected {y.shape}")
    return {"accuracy": float(np.mean(pred == y)), "fit_seconds": fit_s,
            "seconds": time.time() - t0, "n": int(len(y))}


OUT = {"accuracy": Output("accuracy", "fraction"), "fit_seconds": Output("time in run()", "s"),
       "seconds": Output("total time", "s"), "n": Output("images", "count")}

STAGES = [
    Stage("smoke", accuracy, split="val", settings={"time_limit": 2, "images": 20}, timeout_s=60,
          outputs=OUT, scorer=lambda r: 0.0 if r.get("accuracy") is not None else None,
          description="runs end to end on 20 images"),
    Stage("val", accuracy, split="val", settings={"time_limit": 5}, timeout_s=60,
          outputs=OUT, scorer=lambda r: r.get("accuracy"),
          description="2,000 val images, 5 s to prepare"),
    Stage("test", accuracy, split="test", settings={"time_limit": 20}, timeout_s=180,
          outputs=OUT, scorer=lambda r: r.get("accuracy"),
          description="10,000 test images, 20 s to prepare"),
]

# -- 4. the seed -------------------------------------------------------------

SEED = '''\
import numpy as np


def run(train_data, time_limit):
    X, y = train_data

    def predict(Xq):
        d = ((Xq[:, None, :] - X[None, :, :]) ** 2).sum(-1)
        return y[d.argmin(1)]
    return predict
'''

task = Task(
    name="{name}",
    context=CONTEXT,
    candidate=["solution.py"],
    data=DATA_SPLITS,
    stages=STAGES,
    seed_files={"solution.py": SEED},
    source=Path(__file__),
)
