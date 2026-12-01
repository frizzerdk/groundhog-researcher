"""MNIST with 50 labeled images: the base example.

The candidate is `solution.py` with `run(train_data, time_limit) -> predict`.
Ladder: smoke (20 images) -> val (2,000 held-out training images) -> test
(the official 10,000 test images; a test split, so its readings are sealed).

    python task.py prepare          # download once, write data/*.npz
    python task.py loop 6 2         # 6 agent attempts, 2 in parallel
    python task.py loop 30 2 1 blind runs/blind   # $1 cap, blind agents, own run dir
    python task.py status [runs/blind]

The agent CLI is $GROUNDHOG_BACKEND (claude, copilot, codex, antigravity, opencode; default: the
first one installed) with its cheap default model, or $GROUNDHOG_MODEL.
"""

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from groundhog.base.task import Data, Output, Split, Stage, StageFailed, Task

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PER_DIGIT = 5
AGENT_MB, EVAL_MB = 8192, 6144
MACHINE = (f"Machine: one NVIDIA RTX 4090 (24 GB), shared with other running attempts. torch can use it\n"
           f"(CUDA); keep to 3 GB of GPU memory: call torch.cuda.set_per_process_memory_fraction(0.12) first.\n"
           f"Your session and the programs it starts may use {AGENT_MB // 1024} GB of RAM in total, one eval\n"
           f"{EVAL_MB // 1024} GB; past that an allocation fails with MemoryError.\n")

CONTEXT = f"""\
Classify handwritten digits (MNIST, 28x28 grayscale, flattened to 784 values in [0, 1])
using only 50 labeled training images: 5 per digit.

Write `solution.py` with a function `run(train_data, time_limit)`:
- train_data: (X_train, y_train); X_train has shape (50, 784), y_train has shape (50,), labels 0-9.
- time_limit: seconds of compute you may use for training (15 on the working stage, 60 on the
  final stage). Scale the effort with it, but keep the same method.
- Return a callable `predict(X)` that maps an (N, 784) array to N integer labels.

Allowed imports: numpy, scikit-learn, torch, and the Python standard library. No downloads, no other data.
{MACHINE}Ideas that work with few samples: augmentation (shifts, small rotations), better distances,
prototypes, feature extraction. Do not fit on the inputs given to predict (no transduction).
"""


def prepare() -> None:
    if (DATA / "test.npz").exists():
        return
    from sklearn.datasets import fetch_openml
    print("downloading MNIST (once) ...", file=sys.stderr)
    X, y = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff", return_X_y=True)
    X, y = X.astype(np.float32) / 255.0, y.astype(int)
    pool_X, pool_y, test_X, test_y = X[:60000], y[:60000], X[60000:], y[60000:]
    idx = np.concatenate([np.flatnonzero(pool_y[:50000] == d)[:PER_DIGIT] for d in range(10)])
    val = np.random.RandomState(0).choice(np.arange(50000, 60000), 2000, replace=False)
    DATA.mkdir(exist_ok=True)
    np.savez_compressed(DATA / "train.npz", X=pool_X[idx], y=pool_y[idx])
    np.savez_compressed(DATA / "val.npz", X=pool_X[val], y=pool_y[val])
    np.savez_compressed(DATA / "test.npz", X=test_X, y=test_y)


def _load(path: Path):
    with np.load(path) as f:
        return f["X"], f["y"]


def _solution(candidate: Path):
    spec = importlib.util.spec_from_file_location("solution", candidate / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "run", None)):
        raise StageFailed("solution.py defines no run(train_data, time_limit)")
    return mod


def _accuracy(candidate: Path, ctx, n: int = 0):
    train = _load(DATA / "train.npz")
    X, y = _load(ctx.split_paths()[0])
    if n:
        X, y = X[:n], y[:n]
    mod = _solution(candidate)
    t0 = time.time()
    predict = mod.run(train, float(ctx.settings["time_limit"]))
    fit_s = time.time() - t0
    pred = np.asarray(predict(X)).astype(int).reshape(-1)
    if pred.shape != y.shape:
        raise StageFailed(f"predict returned shape {pred.shape}, expected {y.shape}")
    out = {"accuracy": float(np.mean(pred == y)), "fit_seconds": fit_s,
           "seconds": time.time() - t0, "n": int(len(y))}
    for d in range(10):
        out[f"acc_{d}"] = float(np.mean(pred[y == d] == d)) if np.any(y == d) else None
    return out


def smoke(candidate: Path, ctx):
    return _accuracy(candidate, ctx, n=20)


def evaluate(candidate: Path, ctx):
    return _accuracy(candidate, ctx)


ACC = {"accuracy": Output("accuracy", "fraction"), "fit_seconds": Output("fit time", "s"),
       "seconds": Output("total time", "s"), "n": Output("images", "count")}

task = Task(
    name="mnist-50",
    context=CONTEXT,
    candidate=["solution.py"],
    data=Data(splits=[
        Split("train", [DATA / "train.npz"], description="5 labeled images per digit"),
        Split("val", [DATA / "val.npz"], description="2,000 held-out training images"),
        Split("test", [DATA / "test.npz"], test=True, description="official 10,000 test images"),
    ], root=DATA),
    stages=[
        Stage("smoke", smoke, split="val", settings={"time_limit": 3}, timeout_s=60, outputs=ACC,
              scorer=lambda r: 0.0 if r.get("accuracy") is not None else None,
              description="runs end to end on 20 images"),
        Stage("val", evaluate, split="val", settings={"time_limit": 15}, timeout_s=90, outputs=ACC,
              scorer=lambda r: r.get("accuracy"), description="2,000 val images, 15 s budget"),
        Stage("test", evaluate, split="test", settings={"time_limit": 60}, timeout_s=300, outputs=ACC,
              scorer=lambda r: r.get("accuracy"), description="10,000 test images, 60 s budget"),
    ],
    seed_files={"solution.py": (
        "import numpy as np\n\n\n"
        "def run(train_data, time_limit):\n"
        "    X, y = train_data\n\n"
        "    def predict(Xq):\n"
        "        d = ((Xq[:, None, :] - X[None, :, :]) ** 2).sum(-1)\n"
        "        return y[d.argmin(1)]\n"
        "    return predict\n")},
    source=Path(__file__),
)


def main(argv: list[str]) -> None:
    from groundhog.agents import make_agent, make_llm
    from groundhog.core.evaluate import SubprocessRunner
    from groundhog.core.run import Run
    from groundhog.core.tools import ranking_text
    from groundhog.core.util import safe_print
    from groundhog.loop import loop
    from groundhog.strategies.agent import AgentAttempt
    from groundhog.core.learnings import IdeaGraph
    from groundhog.llms.tiers import Tiers
    from groundhog.sandboxes.local import LocalSandbox

    cmd = argv[0] if argv else "status"
    prepare()
    where = {"loop": 5, "status": 1}.get(cmd)
    path = HERE / argv[where] if where and len(argv) > where else HERE
    run = Run(task, path, working_stage="val", runner=SubprocessRunner(memory_mb=EVAL_MB))
    if cmd == "prepare":
        return
    if cmd == "status":
        safe_print(ranking_text(run, 20))
        return
    if cmd == "loop":
        n = int(argv[1]) if len(argv) > 1 else 4
        parallel = int(argv[2]) if len(argv) > 2 else 1
        budget = float(argv[3]) if len(argv) > 3 else None
        exposure = argv[4] if len(argv) > 4 else "full"
        tiers = Tiers(default=make_llm())
        run.learnings = IdeaGraph(run, llm=tiers)
        toolkit = run.toolkit(agent=make_agent(sandbox=LocalSandbox(memory_mb=AGENT_MB)), llm=tiers)
        strategies = [(AgentAttempt(mode="refine", exposure=exposure), 3),
                      (AgentAttempt(mode="fresh", exposure=exposure), 1),
                      (AgentAttempt(mode="cross", exposure=exposure), 1)]
        loop(run, toolkit, strategies, n, seed_strategy=AgentAttempt(mode="fresh", exposure=exposure),
             parallel=parallel, budget_usd=budget)
        return
    raise SystemExit(f"unknown command {cmd!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
