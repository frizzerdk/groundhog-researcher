"""SlopCodeBench harness optimization: make Claude Haiku a better long-horizon coder.

The candidate is a Claude Code harness: the files under `harness/` (CLAUDE.md,
skills/, agents/, commands/, settings.json). SCB copies them into the agent's
~/.claude in each container (see gh_slop.py). The agent and the model stay
fixed; only the harness changes.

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
run to the end (crash, step limit, harness error). The ranking is
lexicographic: solved checkpoints first, then mean pass rate, then lower cost.

SCB needs Linux (Docker). $GH_SCB_CMD is the command prefix that runs
gh_slop.py there; the default runs it on this host:

    python task.py freeze            # baseline run on train; the frozen start
    python task.py calibrate 3       # baseline on dev 3 times: the noise floor
    python task.py status
"""

import json
import math
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

from groundhog.base.task import Data, Output, Split, Stage, StageFailed, Task

HERE = Path(__file__).resolve().parent
SPLITS = json.loads((HERE / "splits.json").read_text(encoding="utf-8"))
RUNS = HERE / ".runs"
FROZEN = HERE / ".frozen"
SHORT = 3
FROZEN_AT = 2
WORKERS = int(os.environ.get("GH_SCB_WORKERS", "3"))
MODEL = {"provider": "claude_code_oauth", "name": "haiku-5.5"}

CONTEXT = """\
SlopCodeBench (SCB) gives a coding agent a program spec in checkpoints. Each
checkpoint extends the spec; the agent keeps changing its own code, and hidden
tests check every checkpoint (new features, errors, and regressions of old
ones). Agents degrade as the code grows: they patch, duplicate, and break old
behavior.

You optimize the harness of the agent: Claude Code driving Claude Haiku. The
harness is the files under `harness/`, copied into the agent's ~/.claude:
- `harness/CLAUDE.md`        memory: instructions read at every session start
- `harness/skills/<name>/SKILL.md`, `harness/agents/<name>.md`, `harness/commands/<name>.md`
- `harness/settings.json`    hooks, permissions, env (SCB's auth and limits override yours)
The model, the CLI version, the prompt and the step limit (100 per checkpoint) are fixed.

The agent works in /workspace on Linux with Python 3.12; it cannot see the tests.
Good harnesses make the agent: read the spec fully, plan for later extension,
test its own code against the spec's examples, keep old behavior working, and stop
when done. Bad harnesses waste the step limit or bloat the context.

Score: checkpoints solved (all tests pass), then mean pass rate, then lower cost.
A harness that makes any problem crash or not finish fails the stage.
"""


# -- running SCB -----------------------------------------------------------------

def scb(args: list[str], harness: Path | None, env: dict, timeout_s: float) -> None:
    prefix = shlex.split(os.environ.get("GH_SCB_CMD", f"{shlex.quote(sys.executable)} {HERE / 'gh_slop.py'}"))
    env = {**os.environ, **env}
    if harness is not None:
        env["GH_CLAUDE_HOME_TEMPLATE"] = str(harness)
    p = subprocess.run(prefix + args, env=env, cwd=HERE, timeout=timeout_s,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise StageFailed(f"slop-code exit {p.returncode}: {(p.stderr or p.stdout)[-1500:]}")


def problems_view(names: list[str], dest: Path, upto: int | None) -> Path:
    """A problems dir holding `names`, each cut to its first `upto` checkpoints."""
    src = Path(os.environ.get("SCBENCH_PROBLEMS_PATH") or Path("~/.cache/scbench/problems").expanduser())
    for n in names:
        shutil.copytree(src / n, dest / n, dirs_exist_ok=True)
        if upto is None:
            continue
        cfg = yaml.safe_load((dest / n / "config.yaml").read_text(encoding="utf-8"))
        keep = sorted(cfg["checkpoints"], key=lambda k: cfg["checkpoints"][k]["order"])[:upto]
        cfg["checkpoints"] = {k: cfg["checkpoints"][k] for k in keep}
        (dest / n / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dest


def run_config(names: list[str], out: Path) -> Path:
    cfg = {"agent": str(HERE / "configs" / "agents" / "claude_code-gh.yaml"),
           "environment": "docker-python3.12-uv", "prompt": "just-solve", "model": MODEL,
           "thinking": "none", "pass_policy": "all-cases", "problems": names,
           "save_dir": str(out.parent), "save_template": out.name}
    p = out.parent / f"{out.name}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return p


def rows(out: Path) -> list[dict]:
    p = out / "checkpoint_results.jsonl"
    if not p.exists():
        raise StageFailed(f"no checkpoint_results.jsonl in {out}")
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def readings(rs: list[dict], names: list[str], expect: dict[str, int]) -> dict:
    by = {n: [r for r in rs if r["problem"] == n] for n in names}
    missing = [n for n in names if len(by[n]) < expect[n] or any(r.get("state") != "ran" for r in by[n])]
    solved = sum(r.get("pass_rate", 0) >= 1.0 for r in rs)
    out = {
        "solved": solved, "checkpoints": len(rs),
        "pass_rate": statistics.fmean(r.get("pass_rate", 0) for r in rs) if rs else 0.0,
        "core_pass_rate": statistics.fmean(r.get("core_pass_rate", 0) for r in rs) if rs else 0.0,
        "iso_solved": sum(r.get("checkpoint_pass_rate", 0) >= 1.0 for r in rs),
        "cost_usd": sum(r.get("cost", 0) for r in rs), "steps": sum(r.get("steps", 0) for r in rs),
        "per_problem": {n: [round(r.get("pass_rate", 0), 4) for r in sorted(by[n], key=lambda r: r["idx"])]
                        for n in names},
        "unfinished": ", ".join(missing),
    }
    if missing:
        raise StageFailed(f"problems did not finish: {out['unfinished']}", out)
    return out


def checkpoint_counts(problems: Path, names: list[str]) -> dict[str, int]:
    return {n: len(yaml.safe_load((problems / n / "config.yaml").read_text(encoding="utf-8"))["checkpoints"])
            for n in names}


def full_run(split: str, upto: int | None, harness: Path | None, tag: str, timeout_s: float) -> dict:
    names = SPLITS[split]
    out = RUNS / f"{tag}-{time.strftime('%Y%m%dT%H%M%S')}"
    problems = problems_view(names, out.with_name(out.name + "-problems"), upto)
    cfg = run_config(names, out)
    scb(["run", "--config", str(cfg), "--num-workers", str(WORKERS)], harness,
        {"SCBENCH_PROBLEMS_PATH": str(problems)}, timeout_s)
    return readings(rows(out), names, checkpoint_counts(problems, names))


def frozen_run(harness: Path, timeout_s: float) -> dict:
    if not (FROZEN / "run").exists():
        raise StageFailed("no frozen baseline; run `python task.py freeze` first")
    names = SPLITS["train"]
    out = RUNS / f"frozen-{time.strftime('%Y%m%dT%H%M%S')}"
    shutil.copytree(FROZEN / "run", out)
    for n in names:
        for cp in (out / n).glob("checkpoint_*"):
            if int(cp.name.rsplit("_", 1)[1]) > FROZEN_AT:
                shutil.rmtree(cp)
    problems = problems_view(names, out.with_name(out.name + "-problems"), FROZEN_AT + 1)
    scb(["run", "--resume", str(out), "--num-workers", str(WORKERS)], harness,
        {"SCBENCH_PROBLEMS_PATH": str(problems)}, timeout_s)
    new = [r for r in rows(out) if r["idx"] == FROZEN_AT + 1]
    return readings(new, names, {n: 1 for n in names})


# -- stages ----------------------------------------------------------------------

def frozen(candidate: Path, ctx):
    return frozen_run(candidate / "harness", ctx.stage.timeout_s)


def short(candidate: Path, ctx):
    return full_run("train", SHORT, candidate / "harness", "short", ctx.stage.timeout_s)


def dev(candidate: Path, ctx):
    return full_run("dev", None, candidate / "harness", "dev", ctx.stage.timeout_s)


def test(candidate: Path, ctx):
    return full_run("test", None, candidate / "harness", "test", ctx.stage.timeout_s)


def rank(r: dict) -> float:
    # Lexicographic as one float: solved checkpoints, then mean pass rate, then
    # cost. pass_rate < 1 and the cost term < 1e-3 keep the order strict.
    return r["solved"] + 0.999 * r["pass_rate"] - min(r["cost_usd"], 999.0) * 1e-6


# The protocol fingerprint covers the harness hook, the split and the pinned
# agent and model configs: a change to any of them is a new protocol.
HELPERS = [HERE / "gh_slop.py", HERE / "splits.json", HERE / "configs" / "agents" / "claude_code-gh.yaml",
           HERE / "configs" / "models" / "haiku-5.5.yaml"]

OUT = {"solved": Output("checkpoints with every test passing", "count"),
       "pass_rate": Output("mean test pass rate per checkpoint", "fraction"),
       "core_pass_rate": Output("mean core-test pass rate", "fraction"),
       "iso_solved": Output("checkpoints solved, ignoring regression tests", "count"),
       "cost_usd": Output("API-equivalent agent cost", "USD"),
       "steps": Output("agent steps", "count"),
       "per_problem": Output("pass rate per checkpoint, per problem", "", "json")}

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


def freeze() -> None:
    """Run the baseline harness on train once; its first checkpoints are the frozen start."""
    if (FROZEN / "run").exists():
        raise SystemExit(f"{FROZEN / 'run'} exists; the frozen start never changes")
    names = SPLITS["train"]
    out = RUNS / f"freeze-{time.strftime('%Y%m%dT%H%M%S')}"
    problems = problems_view(names, out.with_name(out.name + "-problems"), FROZEN_AT)
    scb(["run", "--config", str(run_config(names, out)), "--num-workers", str(WORKERS)],
        baseline_dir(), {"SCBENCH_PROBLEMS_PATH": str(problems)}, 6 * 3600)
    print(json.dumps(readings(rows(out), names, checkpoint_counts(problems, names)), indent=1))
    FROZEN.mkdir(exist_ok=True)
    shutil.copytree(out, FROZEN / "run")


def calibrate(k: int) -> None:
    """Run the baseline harness on dev k times; the spread is the noise floor for selection."""
    results = [full_run("dev", None, baseline_dir(), f"calibrate{i}", 12 * 3600) for i in range(k)]
    scores = [rank(r) for r in results]
    report = {"runs": results, "scores": scores, "mean": statistics.fmean(scores),
              "sd": statistics.stdev(scores) if k > 1 else math.nan}
    (HERE / "calibration.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"dev baseline: {report['mean']:.3f} +- {report['sd']:.3f} over {k} runs")


def main(argv: list[str]) -> None:
    from groundhog.core.run import Run
    from groundhog.core.tools import ranking_text

    cmd = argv[0] if argv else "status"
    if cmd == "freeze":
        return freeze()
    if cmd == "calibrate":
        return calibrate(int(argv[1]) if len(argv) > 1 else 3)
    if cmd == "status":
        print(ranking_text(Run(task, HERE), 20))
        return
    raise SystemExit(f"unknown command {cmd!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
