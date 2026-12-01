"""Kaggle "Squares in Squares": pack n unit squares (n = 1..1000) into the smallest square.

The candidate is a packing store: one file `packings/nNNNN.csv` per n. A missing
n counts as the grid packing, as in the official metric. Everything else an
attempt writes (solver code, notes) is kept as an artifact.

Ladder: fast (float overlap check) -> certified (the official metric, with
interval arithmetic). Both stages cache their per-file result by content hash,
so a stage only does work for the n that changed. There is no test split: the
Kaggle leaderboard uses this same metric, and submitting is a human decision.

    python task.py status
    python task.py loop 4 2         # 4 agent attempts, 2 in parallel
    python task.py loop 4 2 opus    # the same with a named agent model
    python task.py loop 30 2 - 1 blind runs/blind   # default model, $1 cap, blind agents, own run dir
    python task.py status runs/blind

The agent CLI is $GROUNDHOG_BACKEND (claude, copilot, codex, antigravity, opencode; default: the
first one installed). The learnings use its cheap default model, or $GROUNDHOG_MODEL.
"""

import csv
import hashlib
import io
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import metric  # noqa: E402

from groundhog.base.task import Data, Output, Split, Stage, Task  # noqa: E402

N_MAX = 1000
CACHE = HERE / ".cache"
AGENT_MB, EVAL_MB = 8192, 6144
MACHINE = (f"Machine: one NVIDIA RTX 4090 (24 GB), shared with other running attempts. torch can use it\n"
           f"(CUDA); keep to 3 GB of GPU memory: call torch.cuda.set_per_process_memory_fraction(0.12) first.\n"
           f"Your session and the programs it starts may use {AGENT_MB // 1024} GB of RAM in total, one eval\n"
           f"{EVAL_MB // 1024} GB; past that an allocation fails with MemoryError.\n")


def grid_L(n: int) -> int:
    return math.isqrt(n - 1) + 1


GRID_TOTAL = sum(metric.infeasible_score(n) for n in range(1, N_MAX + 1))

CONTEXT = f"""\
Pack n unit squares into the smallest possible square, for every n = 1..{N_MAX}.
Squares may rotate and touch but must not overlap.

Score per n: L / sqrt(n) - 1, where L is the side of the bounding square
(max of x-extent and y-extent over all corners). The total is the sum over n; lower is better.
A missing or invalid packing for n is charged the grid packing (L = ceil(sqrt(n))).
The grid total is {GRID_TOTAL:.4f}. The reported score is `saved` = grid total - your total
(higher is better).

The candidate is the packing store: `packings/nNNNN.csv` (4-digit n), one file per n, with
header `square_id,x,y,angle` and exactly n rows, square_id 0..n-1. x, y = the square's center;
angle in radians. Values must be plain decimal literals (e.g. 2.70710678118654752440 or 1.5e-3);
you may write many digits. Keep only packings that beat the grid; a missing n costs the grid score.

Checking: the official metric certifies non-overlap with interval arithmetic. Touching
squares are fine, but rounding can make two squares overlap by 1e-17: leave a tiny gap
(about 1e-12) or write enough digits.

`best_known.csv` (in your workspace) lists the best side lengths from the literature
(Friedman / Ellsworth tables). For n above ~325 the literature is mostly the grid,
but the Kaggle leaders are near a total of 22.1 versus 25.8 for the literature: most of the
gain is at large n, from constructions such as tilted strips of squares between grid blocks.
Small n (2..100) have known optimal or near-optimal packings that are hard to beat.

Write solver code in your workspace (it is kept with the attempt). Python with numpy,
mpmath and torch: {sys.executable}
{MACHINE}"""


# -- per-file checks, cached by content hash ----------------------------------

def _rows(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text)))


def _n_of(name: str) -> int:
    if not (name.startswith("n") and name.endswith(".csv") and name[1:-4].isdigit()):
        raise ValueError(f"bad file name {name!r}; use nNNNN.csv")
    n = int(name[1:-4])
    if not 1 <= n <= N_MAX:
        raise ValueError(f"n={n} out of range")
    return n


def check_fast(args) -> dict:
    """Float-only check: overlapping pairs fail; touching pairs stay 'undecided'."""
    n, text = args
    rows = _rows(text)
    err = metric._validate_puzzle(n, rows)
    if err:
        return {"n": n, "ok": False, "reason": err}
    try:
        squares = [metric.Square(metric.parse_value_float(r["x"]), metric.parse_value_float(r["y"]),
                                 metric.parse_value_float(r["angle"]))
                   for r in sorted(rows, key=lambda r: int(r["square_id"]))]
    except (ValueError, KeyError) as e:
        return {"n": n, "ok": False, "reason": f"parse: {e}"}
    undecided = 0
    for i, j in metric.sort_and_sweep(squares):
        res = metric.sat_check_float(squares[i], squares[j])
        if res == "overlapping":
            return {"n": n, "ok": False, "reason": f"squares {i} and {j} overlap"}
        undecided += res == "undecided"
    xs = [c[0] for s in squares for c in s.corners_float()]
    ys = [c[1] for s in squares for c in s.corners_float()]
    L = max(max(xs) - min(xs), max(ys) - min(ys))
    return {"n": n, "ok": True, "L": L, "undecided": undecided}


def check_certified(args) -> dict:
    n, text = args
    _, _, L, reason = metric.evaluate_single_puzzle(n, _rows(text))
    if L is None:
        return {"n": n, "ok": False, "reason": reason}
    return {"n": n, "ok": True, "L": float(L), "L_text": L}


def _cached(kind: str, fn, files: dict[int, str], workers: int) -> dict[int, dict]:
    salt = hashlib.sha256((HERE / "metric.py").read_bytes()).hexdigest()[:12]
    d = CACHE / kind
    d.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for n, text in files.items():
        key = hashlib.sha256(f"{salt}|{n}|{text}".encode()).hexdigest()
        p = d / f"{key}.json"
        if p.exists():
            out[n] = json.loads(p.read_text(encoding="utf-8"))
        else:
            todo.append((n, text, p))
    if todo:
        args = [(n, text) for n, text, _ in todo]
        if workers > 1 and len(todo) >= 4:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(fn, args))
        else:
            results = [fn(a) for a in args]
        for (n, _, p), r in zip(todo, results):
            tmp = p.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(r), encoding="utf-8")
            os.replace(tmp, p)
            out[n] = r
    return out


def _measure(candidate: Path, ctx, kind: str, fn) -> dict:
    files, bad = {}, []
    for p in sorted((candidate / "packings").glob("*.csv")):
        try:
            files[_n_of(p.name)] = p.read_text(encoding="utf-8")
        except ValueError as e:
            bad.append(str(e))
    results = _cached(kind, fn, files, int(ctx.settings.get("workers", 1)))
    per_n, infeasible = {}, []
    for n, r in sorted(results.items()):
        if r["ok"]:
            per_n[n] = min(r["L"] / math.sqrt(n) - 1.0, metric.infeasible_score(n))
        else:
            infeasible.append(f"n={n}: {r['reason']}")
    total = GRID_TOTAL - sum(metric.infeasible_score(n) - s for n, s in per_n.items())
    improved = {n: s for n, s in per_n.items() if s < metric.infeasible_score(n) - 1e-12}
    gains = sorted(((metric.infeasible_score(n) - s, n) for n, s in improved.items()), reverse=True)
    out = {
        "total": total, "saved": GRID_TOTAL - total, "files": len(files), "improved": len(improved),
        "infeasible": len(infeasible) + len(bad),
        "infeasible_list": "; ".join((bad + infeasible)[:10]),
        "top_gains": ", ".join(f"n={n}:{g:.4f}" for g, n in gains[:8]),
        "per_n": {str(n): round(s, 12) for n, s in per_n.items()},
    }
    if kind == "fast":
        out["undecided_pairs"] = sum(r.get("undecided", 0) for r in results.values() if r["ok"])
    return out


def fast(candidate: Path, ctx):
    return _measure(candidate, ctx, "fast", check_fast)


def certified(candidate: Path, ctx):
    return _measure(candidate, ctx, "certified", check_certified)


OUT = {"total": Output("sum of L/sqrt(n)-1 over n=1..1000", "score"),
       "saved": Output("grid total minus total", "score"),
       "files": Output("packing files", "count"), "improved": Output("n better than grid", "count"),
       "infeasible": Output("rejected packing files", "count"),
       "per_n": Output("per-n score of each present file", "", "json")}

task = Task(
    name="squares-in-squares",
    context=CONTEXT,
    candidate=["packings/*.csv"],
    data=Data(splits=[Split("puzzles", [HERE / "puzzles.json"],
                            description=f"n = 1..{N_MAX}; a missing n counts as the grid")], root=HERE),
    stages=[
        Stage("fast", fast, split="puzzles", settings={"workers": 4}, timeout_s=600, outputs=OUT,
              helpers=[HERE / "metric.py"], libs=["mpmath"], scorer=lambda r: r.get("saved"),
              description="float overlap check; touching pairs undecided"),
        Stage("certified", certified, split="puzzles", settings={"workers": 4}, timeout_s=3600,
              outputs=OUT, helpers=[HERE / "metric.py"], libs=["mpmath"],
              scorer=lambda r: r.get("saved"), description="the official metric (interval arithmetic)"),
    ],
    seed_files={
        "packings/n0001.csv": "square_id,x,y,angle\n0,0.5,0.5,0\n",
        "best_known.csv": (HERE / "best_known.csv").read_text(encoding="utf-8"),
    },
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

    if not (HERE / "puzzles.json").exists():
        (HERE / "puzzles.json").write_text(json.dumps({"n": [1, N_MAX]}) + "\n", encoding="utf-8")
    cmd = argv[0] if argv else "status"
    where = {"loop": 6, "status": 1}.get(cmd)
    path = HERE / argv[where] if where and len(argv) > where else HERE
    run = Run(task, path, working_stage="certified", runner=SubprocessRunner(memory_mb=EVAL_MB))
    if cmd == "status":
        safe_print(ranking_text(run, 20))
        return
    if cmd == "loop":
        n = int(argv[1]) if len(argv) > 1 else 4
        parallel = int(argv[2]) if len(argv) > 2 else 1
        budget = float(argv[4]) if len(argv) > 4 else None
        model = argv[3] if len(argv) > 3 and argv[3] != "-" else None
        exposure = argv[5] if len(argv) > 5 else "full"
        tiers = Tiers(default=make_llm())
        run.learnings = IdeaGraph(run, llm=tiers)
        toolkit = run.toolkit(agent=make_agent(model=model, sandbox=LocalSandbox(memory_mb=AGENT_MB)), llm=tiers)
        strategies = [(AgentAttempt(mode="refine", exposure=exposure), 3),
                      (AgentAttempt(mode="fresh", exposure=exposure), 1),
                      (AgentAttempt(mode="cross", exposure=exposure), 1)]
        loop(run, toolkit, strategies, n, seed_strategy=AgentAttempt(mode="fresh", exposure=exposure),
             parallel=parallel, budget_usd=budget)
        return
    raise SystemExit(f"unknown command {cmd!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
