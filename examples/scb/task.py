"""SlopCodeBench harness optimization: make Claude Haiku a better long-horizon coder.

The candidate is a Claude Code harness: the files under `harness/` (CLAUDE.md,
skills/, agents/, commands/, settings.json). localscb.py copies them into the
`.claude/` dir of each problem's work dir, as project config. The agent and the
model stay fixed; only the harness changes.

Data: the 36 SCB problems, frozen into train / dev / test (12 each, 4 per
difficulty; see split.py). Test is sealed.

Ladder (cheap -> expensive):
  frozen  train problems, resumed from a frozen baseline run at checkpoint K;
          the agent does only checkpoint K+1. Cheap, but it measures how the
          harness copes with code it did not write.
  short   train problems from scratch, the first SHORT checkpoints.
  dev     dev problems, every checkpoint. The working stage for selection.
  test    test problems, every checkpoint. Sealed.

Fitness: a gate, then a ranking. The gate fails a stage when a problem did not
run to the end (crash, timeout, missing checkpoint). A checkpoint that hits the
step limit is counted (step_limit), not a gate failure. The ranking is
lexicographic: solved checkpoints first, then mean pass rate, then lower cost.

localscb.py replays SCB on this host without Docker: `claude -p` in a local work
dir with Claude's own permission sandbox, then the hidden tests with pytest.
host_skip.json lists what this host cannot run: problems whose reference solution
fails here, and single tests it fails (dropped from the totals).

    python task.py freeze            # baseline run on train; the frozen start
    python task.py freeze --resume .runs/freeze-<stamp>         # after a kill
    python task.py calibrate 3       # baseline on dev 3 times: the noise floor
    python task.py calibrate 3 --resume .runs/calibrate-<stamp>   # after a kill
    python task.py status
    python task.py loop 2 1 opus     # 2 agent attempts on the harness, 1 at a time

The harness under test is always Claude Code with Haiku. The agent that edits the
harness is $GROUNDHOG_BACKEND (default: the first agent CLI installed); name a
strong model for it, as its cheap default is weak for this work.
"""

import json
import math
import os
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import localscb
from groundhog.base.task import Data, Output, Split, Stage, StageFailed, Task

HERE = Path(__file__).resolve().parent
SPLITS = json.loads((HERE / "splits.json").read_text(encoding="utf-8"))
RUNS = HERE / ".runs"
FROZEN = HERE / ".frozen"
SHORT = 3
FROZEN_AT = 2
WORKERS = int(os.environ.get("GH_SCB_WORKERS", "4"))
FINISHED = {"success", "error_max_turns"}

CONTEXT = """\
SlopCodeBench (SCB) gives a coding agent a program spec in checkpoints. Each
checkpoint extends the spec; the agent keeps changing its own code, and hidden
tests check every checkpoint (new features, errors, and regressions of old
ones). Agents degrade as the code grows: they patch, duplicate, and break old
behavior.

You optimize the harness of the agent: Claude Code driving Claude Haiku. The
harness is the files under `harness/`, copied into the `.claude/` dir of the
agent's work dir (project config; the agent cannot edit it):
- `harness/CLAUDE.md`        memory: instructions read at every session start
- `harness/skills/<name>/SKILL.md`, `harness/agents/<name>.md`, `harness/commands/<name>.md`
- `harness/settings.json`    hooks, env (the runner's permission flags override yours)
The model, the CLI version, the prompt and the step limit (100 per checkpoint) are fixed.

The agent works in its own work dir (Windows host, Python 3.12, uv); it cannot see the tests.
Good harnesses make the agent: read the spec fully, plan for later extension,
test its own code against the spec's examples, keep old behavior working, and stop
when done. Bad harnesses waste the step limit or bloat the context.

Score: checkpoints solved (all tests pass), then mean pass rate, then lower cost.
A harness that makes any problem crash or time out fails the stage.
"""


# -- running SCB -----------------------------------------------------------------

def host_ok(names: list[str]) -> list[str]:
    """Drop the problems whose own reference solution fails on this host (see host_skip.json)."""
    return [n for n in names if n not in localscb.HOST["problems"]]


def readings(rs: list[dict], names: list[str], expect: dict[str, int], failed: bool = False) -> dict:
    """`failed` adds the failed test names: only for train, so dev and test stay hidden."""
    by = {n: [r for r in rs if r["problem"] == n] for n in names}
    groups: dict[str, list[int]] = {}
    for r in rs:
        for g, (p, t) in (r.get("groups") or {}).items():
            groups.setdefault(g, [0, 0])
            groups[g][0] += p
            groups[g][1] += t
    missing = [n for n in names if len(by[n]) < expect[n]
               or any(r.get("state") != "ran" or r.get("agent_status") not in FINISHED for r in by[n])]
    out = {
        "solved": sum(r.get("total", 0) > 0 and r.get("pass_rate", 0) >= 1.0 for r in rs),
        "checkpoints": len(rs),
        "pass_rate": statistics.fmean(r.get("pass_rate", 0) for r in rs) if rs else 0.0,
        "core_pass_rate": statistics.fmean(r.get("core_pass_rate", 0) for r in rs) if rs else 0.0,
        "iso_solved": sum(r.get("total", 0) > 0 and r.get("checkpoint_pass_rate", 0) >= 1.0 for r in rs),
        "cost_usd": sum(r.get("cost", 0) for r in rs), "steps": sum(r.get("steps", 0) for r in rs),
        "step_limit": sum(r.get("agent_status") == "error_max_turns" for r in rs),
        "per_problem": {n: [round(r.get("pass_rate", 0), 4) for r in sorted(by[n], key=lambda r: r["idx"])]
                        for n in names},
        "group_pass_rate": {g: round(p / t, 4) for g, (p, t) in sorted(groups.items()) if t},
        "unfinished": ", ".join(missing),
    }
    if failed:
        out["failed_tests"] = {f"{r['problem']}/{r['checkpoint']}": r.get("failed", []) for r in rs
                               if r.get("failed")}
    if missing:
        raise StageFailed(f"problems did not finish: {out['unfinished']}", out)
    return out


def expected(names: list[str], upto: int | None) -> dict[str, int]:
    return {n: min(upto or 99, len(localscb.checkpoints(localscb.config(n)))) for n in names}


def full_run(split: str, upto: int | None, harness: Path | None, tag: str, out: Path | None = None) -> dict:
    names = host_ok(SPLITS[split])
    out = out or RUNS / f"{tag}-{time.strftime('%Y%m%dT%H%M%S')}"
    rs = localscb.run(names, harness, out, WORKERS, upto, log=log_to(out))
    return readings(rs, names, expected(names, upto), failed=split == "train")


def frozen_start(n: str) -> Path:
    return FROZEN / "run" / n / localscb.checkpoints(localscb.config(n))[FROZEN_AT - 1] / "snapshot"


def frozen_run(harness: Path) -> dict:
    if not (FROZEN / "run").exists():
        raise StageFailed("no frozen baseline; run `python task.py freeze` first")
    names = host_ok(SPLITS["train"])
    out = RUNS / f"frozen-{time.strftime('%Y%m%dT%H%M%S')}"
    rs = localscb.run(names, harness, out, WORKERS, FROZEN_AT + 1, {n: frozen_start(n) for n in names},
                      first=FROZEN_AT + 1, log=log_to(out))
    return readings(rs, names, {n: 1 for n in names}, failed=True)


def log_to(out: Path):
    out.mkdir(parents=True, exist_ok=True)

    def log(line: str) -> None:
        with open(out / "progress.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)
    return log


# -- stages ----------------------------------------------------------------------

def frozen(candidate: Path, ctx):
    return frozen_run(candidate / "harness")


def short(candidate: Path, ctx):
    return full_run("train", SHORT, candidate / "harness", "short")


def dev(candidate: Path, ctx):
    return full_run("dev", None, candidate / "harness", "dev")


def test(candidate: Path, ctx):
    return full_run("test", None, candidate / "harness", "test")


def rank(r: dict) -> float:
    # Lexicographic as one float: solved checkpoints, then mean pass rate, then
    # cost. pass_rate < 1 and the cost term < 1e-3 keep the order strict.
    return r["solved"] + 0.999 * r["pass_rate"] - min(r["cost_usd"], 999.0) * 1e-6


# The protocol fingerprint covers the runner (agent flags, prompt, grading), the
# split and the host skip list: a change to any of them is a new protocol.
HELPERS = [HERE / "localscb.py", HERE / "splits.json", HERE / "host_skip.json"]

OUT = {"solved": Output("checkpoints with every test passing", "count"),
       "pass_rate": Output("mean test pass rate per checkpoint", "fraction"),
       "core_pass_rate": Output("mean core-test pass rate", "fraction"),
       "iso_solved": Output("checkpoints solved, ignoring regression tests", "count"),
       "cost_usd": Output("API-equivalent agent cost", "USD"),
       "steps": Output("agent steps", "count"),
       "step_limit": Output("checkpoints that hit the step limit", "count"),
       "per_problem": Output("pass rate per checkpoint, per problem", "", "json"),
       "group_pass_rate": Output("pass rate per test group (core, functionality, error, regression)", "", "json"),
       "failed_tests": Output("failed test names per checkpoint (train only)", "", "json")}

SEED_CLAUDE_MD = "# Harness\n\nNo extra instructions yet: this is the SCB baseline.\n"

task = Task(
    name="scb-harness",
    context=CONTEXT,
    candidate=["harness/**"],
    data=Data(splits=[
        Split("train", [HERE / "splits.json"], description="12 problems; the frozen and short stages"),
        Split("dev", [HERE / "splits.json"], description="12 problems; the selection stage"),
        Split("test", [HERE / "splits.json"], test=True, description="12 problems; sealed"),
    ], root=HERE),
    stages=[
        Stage("frozen", frozen, split="train", timeout_s=3 * 3600, outputs=OUT, scorer=rank, helpers=HELPERS,
              description=f"train, resumed at checkpoint {FROZEN_AT}; one checkpoint each"),
        Stage("short", short, split="train", timeout_s=6 * 3600, outputs=OUT, scorer=rank, helpers=HELPERS,
              description=f"train from scratch, first {SHORT} checkpoints"),
        Stage("dev", dev, split="dev", timeout_s=12 * 3600, outputs=OUT, scorer=rank, helpers=HELPERS,
              description="dev, every checkpoint"),
        Stage("test", test, split="test", timeout_s=12 * 3600, outputs=OUT, scorer=rank, helpers=HELPERS,
              description="test, every checkpoint; sealed"),
    ],
    seed_files={"harness/CLAUDE.md": SEED_CLAUDE_MD},
    ignore=[".runs/*", ".frozen/*"],
    source=Path(__file__),
)


# -- driver commands -------------------------------------------------------------

def baseline_dir() -> Path:
    d = RUNS / "baseline-harness"
    d.mkdir(parents=True, exist_ok=True)
    (d / "CLAUDE.md").write_text(SEED_CLAUDE_MD, encoding="utf-8")
    return d


def freeze(resume: Path | None = None) -> None:
    """Run the baseline harness on train once; its first checkpoints are the frozen start.

    Every train problem gets a start, also the host-skipped ones: a later runner
    fix can bring a problem back, and the frozen start never changes.
    `resume` is the dir of an unfinished freeze: its finished problems are kept.
    """
    if (FROZEN / "run").exists():
        raise SystemExit(f"{FROZEN / 'run'} exists; the frozen start never changes")
    names = SPLITS["train"]
    out = resume or RUNS / f"freeze-{time.strftime('%Y%m%dT%H%M%S')}"
    rs = localscb.run(names, baseline_dir(), out, WORKERS, FROZEN_AT, log=log_to(out))
    try:
        print(json.dumps(readings(rs, names, expected(names, FROZEN_AT)), indent=1))
    except StageFailed as e:
        raise SystemExit(f"not frozen: {e.reason}; the run is kept in {out}")
    FROZEN.mkdir(exist_ok=True)
    shutil.copytree(out, FROZEN / "run")


def calibrate(k: int, resume: Path | None = None) -> None:
    """Run the baseline harness on dev k times, side by side; the spread is the noise floor.
    `resume` is the dir of a killed calibration: its finished problems are kept."""
    root = resume or RUNS / f"calibrate-{time.strftime('%Y%m%dT%H%M%S')}"

    def one(i: int) -> dict:
        try:
            return full_run("dev", None, baseline_dir(), "", root / f"run{i}")
        except StageFailed as e:
            return {**e.readings, "failed": e.reason}

    with ThreadPoolExecutor(max_workers=k) as pool:
        results = list(pool.map(one, range(k)))
    scores = [rank(r) for r in results]
    report = {"runs": results, "scores": scores, "mean": statistics.fmean(scores),
              "sd": statistics.stdev(scores) if k > 1 else math.nan}
    (HERE / "calibration.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"dev baseline: {report['mean']:.3f} +- {report['sd']:.3f} over {k} runs")


def main(argv: list[str]) -> None:
    from groundhog.core.run import Run
    from groundhog.core.tools import ranking_text
    from groundhog.core.util import safe_print

    cmd = argv[0] if argv else "status"
    resume = Path(argv[argv.index("--resume") + 1]) if "--resume" in argv else None
    if cmd == "freeze":
        return freeze(resume)
    if cmd == "calibrate":
        return calibrate(int(argv[1]) if len(argv) > 1 and argv[1].isdigit() else 3, resume)
    if cmd == "status":
        safe_print(ranking_text(Run(task, HERE), 20))
        return
    if cmd == "loop":
        from groundhog.agents import make_agent, make_llm
        from groundhog.loop import loop
        from groundhog.strategies.agent import AgentAttempt
        from groundhog.core.learnings import IdeaGraph
        from groundhog.llms.tiers import Tiers

        n = int(argv[1]) if len(argv) > 1 else 2
        parallel = int(argv[2]) if len(argv) > 2 else 1
        model = argv[3] if len(argv) > 3 else None
        run = Run(task, HERE, working_stage="frozen")
        tiers = Tiers(default=make_llm())
        run.learnings = IdeaGraph(run, llm=tiers)
        toolkit = run.toolkit(agent=make_agent(model=model), llm=tiers)
        # One frozen eval takes 10-15 min: a session has time for about four.
        knobs = {"timeout_s": 4 * 3600.0, "rounds": 1}
        strategies = [(AgentAttempt(mode="refine", **knobs), 3), (AgentAttempt(mode="fresh", **knobs), 1)]
        loop(run, toolkit, strategies, n, seed_strategy=AgentAttempt(mode="fresh", **knobs),
             parallel=parallel)
        return
    raise SystemExit(f"unknown command {cmd!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
