"""`groundhog` / `ghg`: the run from the command line.

Every command works on one task file (default ./task.py, attribute `task`)
and its run dir (default: the task file's dir). The CLI calls the same
attempt steps as the loop and the agent tools; it is not special.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from groundhog.base.history import FAILED
from groundhog.base.task import Task
from groundhog.core.run import CORE_DIRECTION, CapError, GateError, Run
from groundhog.core.tools import attempt_text, first_line, outcomes_text, ranking_text
from groundhog.core.util import safe_print
from groundhog.core.views import score_text


def load_task(path: Path, attr: str = "task") -> Task:
    path = Path(path).resolve()
    if not path.exists():
        raise SystemExit(f"no task file at {path} (use --task)")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    task = getattr(mod, attr, None)
    if not isinstance(task, Task):
        raise SystemExit(f"{path} defines no Task named {attr!r}")
    return task


def open_run(args) -> Run:
    task_path = Path(args.task or os.environ.get("GROUNDHOG_TASK") or "task.py")
    task = load_task(task_path)
    try:
        return Run(task, Path(args.run_dir) if args.run_dir else task_path.resolve().parent,
                   working_stage=getattr(args, "working_stage", None))
    except ValueError as e:
        raise SystemExit(str(e))


def unranked(run: Run) -> list:
    """Done attempts with no reading at the working stage that compares with a reading taken
    here and now: they were measured on another PC, or before the task's evaluation changed."""
    measured = {m.attempt for m in run.views().comparable(run.working_stage)}
    return [a for a in run.history if a.ok and a.id not in measured]


# -- commands ---------------------------------------------------------------

def cmd_status(run: Run, args) -> None:
    print(f"task {run.task.name} | working stage {run.working_stage} | "
          f"{sum(1 for _ in run.history)} attempts")
    print(ranking_text(run, args.n))
    open_ws = run.open_workspaces()
    if open_ws:
        print("\nopen workspaces:")
        for ws in open_ws:
            print(f"  {ws.label} | {ws.producer} | parent {ws.parent[:10] if ws.parent else '-'} | {ws.path}")
    pcs = sorted({m.machine.get("host", "?") for m in run.store.all()})
    if len(pcs) > 1:
        print(f"\nreadings come from {len(pcs)} PCs: {', '.join(pcs)}")
    missing = unranked(run)
    if missing:
        print(f"\n{len(missing)} attempts are not in the ranking: they have no reading at stage "
              f"{run.working_stage} that counts on this PC\n  (measured on another PC, or before the stage, "
              f"the data or the evaluation changed).\n  to measure them here: `groundhog eval unranked`")
    backlog = getattr(run.learnings, "backlog", None)
    if backlog is not None:
        attempts, ideas = backlog()
        print(f"\nlearnings: {len(run.learnings.nodes('idea'))} ideas | backlog {len(attempts)} attempts "
              f"to link, {len(ideas)} ideas to conclude | ${run.learnings.cost():.3f} spent (ghg learnings)")
        if attempts or ideas:
            print("  to do them: `groundhog learnings update` (needs a backend), "
                  "or with your own agent: `groundhog guide learnings`")


def cmd_attempts(run: Run, args) -> None:
    for a in run.history:
        print(f"{a.short:>5} {a.id[:10]} {a.status:<6} {a.producer:<14} "
              f"parent={a.parent[:7] if a.parent else '-':<7} ${a.cost_usd:.3f} | {a.name}"
              + (f" | {first_line(a.failure, 50)}" if a.failure else ""))


def cmd_show(run: Run, args) -> None:
    if args.file:
        sys.stdout.write(run.history.read(args.ref, args.file).decode("utf-8", errors="replace"))
    else:
        print(attempt_text(run, args.ref))


def cmd_eval(run: Run, args) -> None:
    if args.target == "unranked":
        todo = unranked(run)
        for i, a in enumerate(todo, 1):
            ms = run.measure(a.id, through=args.through, taken_by="cli")
            last = ms[-1]
            score = run.task.stage(last.stage).scorer(last.values()) if last.ok else None
            print(f"[{i}/{len(todo)}] {a.id[:10]} {a.name[:50]} | [{last.stage}] "
                  + (f"score={score_text(score)}" if last.ok else "FAILED: " + last.errors[0][:200]), flush=True)
        print(ranking_text(run, 10) if todo else "every done attempt is in the ranking")
        return
    target = Path(args.target)
    if target.is_dir() or target.suffix == ".py":
        from groundhog.core.evaluate import run_ladder
        import shutil
        import tempfile
        through = args.through or run.working_stage
        if not args.final:
            run._capped([s.name for s in run.task.ladder(through)], steering=True)
        with tempfile.TemporaryDirectory(prefix="gh-eval-") as td:
            if target.is_dir():
                shutil.copytree(target, td, dirs_exist_ok=True)
            else:
                shutil.copyfile(target, Path(td) / run.task.candidate[0])
            outcomes = run_ladder(run.task, Path(td), through=through, seed=run.settings.seed, runner=run.runner)
        print(outcomes_text(run, outcomes))
        if not all(o.ok for o in outcomes):
            raise SystemExit(1)
        return
    try:
        ms = run.measure(args.target, through=args.through, steering=not args.final, taken_by="cli")
    except CapError as e:
        raise SystemExit(f"{e}. Use --final for a non-steering measurement.")
    for m in ms:
        vals = ", ".join(f"{k}={v}" for k, v in m.values().items())
        stage = run.task.stage(m.stage)
        score = stage.scorer(m.values()) if m.ok else None
        state = "sealed" if m.sealed else ("ok" if m.ok else "FAILED: " + m.errors[0][:300])
        print(f"{m.id} [{m.stage}] {state} score={score_text(score)} | {vals}")
    if not all(m.ok for m in ms):
        raise SystemExit(1)


def cmd_best(run: Run, args) -> None:
    views = run.views(steering=not args.final)
    best = views.best(args.stage or run.working_stage)
    if not best:
        raise SystemExit("no scored attempt")
    a, s = best
    print(f"{a.short} {a.id[:10]} {score_text(s.score)} (+-{s.spread:.2g}, n={s.n}) | {a.name}")


def cmd_trunks(run: Run, args) -> None:
    for t in run.views().trunks(args.stage or run.working_stage):
        print(" -> ".join(a.short for a in t))


def _thinking_store(run: Run, args):
    """The default store, with every LLM tier on the backend's model."""
    from groundhog.agents import make_llm
    from groundhog.core.learnings import IdeaGraph
    from groundhog.llms.tiers import Tiers

    tiers = Tiers(default=make_llm(args.backend, args.model))
    run.learnings = IdeaGraph(run, llm=tiers)
    return tiers


def cmd_learnings(run: Run, args) -> None:
    store = run.learnings
    op, rest = args.op, args.args
    if op == "list":
        print(store.get())
    elif op == "show":
        print(store.get(" ".join(rest)))
    elif op == "search":
        print(store.search(" ".join(rest)))
    elif op == "anchor":
        if len(rest) != 2:
            raise SystemExit('usage: learnings anchor <name> "<text>"')
        print(f"anchor {store.anchor(rest[0], rest[1], by=args.by)} set")
    elif op == "promote":
        print(f"{store.promote(rest[0], by=args.by)} is an anchor")
    elif op == "job":
        job = store.job()
        safe_print(f"job {job[0]}\n\n{job[1]}" if job else "no jobs")
    elif op == "answer":
        if len(rest) != 2:
            raise SystemExit("usage: learnings answer <job id> <answer file>")
        raw = Path(rest[1]).read_bytes()
        text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
        try:
            store.answer(rest[0], text)
        except (KeyError, ValueError) as e:
            raise SystemExit(f"not applied: {e.args[0]}")
        attempts, ideas = store.backlog()
        print(f"applied {rest[0]} | backlog {len(attempts)} attempts to link, {len(ideas)} ideas to conclude")
    elif op not in ("rebuild", "update"):
        print(store.get(" ".join([op, *rest])))
    else:
        _thinking_store(run, args)
        store = run.learnings
        if op == "rebuild":
            store.rebuild(full=args.full)
        while True:
            attempts, ideas = store.backlog()
            if not attempts and not ideas:
                break
            cost = store.update()
            left = store.backlog()
            print(f"linked {len(attempts) - len(left[0])} | {len(store.nodes('idea'))} ideas | "
                  f"backlog {len(left[0])} attempts + {len(left[1])} ideas | ${cost:.3f} "
                  f"(total ${store.cost():.3f})",
                  flush=True)
            if left == (attempts, ideas):
                break
        print(store.get())


def cmd_stage(run: Run, args) -> None:
    if args.stage:
        try:
            run.raise_working_stage(args.stage)
        except ValueError as e:
            raise SystemExit(str(e))
    print(f"working stage: {run.working_stage}")


def cmd_remote(run: Run, args) -> None:
    from groundhog.core.sync import Sync

    url = Sync(run).remote(args.url)
    print(f"record remote: {url}" if url else "no record remote; set one with `groundhog remote <url>`")


def cmd_identity(run: Run, args) -> None:
    value = args.who
    if value == "git":
        got = [subprocess.run(["git", "config", "--get", k], capture_output=True, text=True).stdout.strip()
               for k in ("user.name", "user.email")]
        if not all(got):
            raise SystemExit("git has no user.name and user.email on this PC")
        value = f"{got[0]} <{got[1]}>"
    try:
        who = run.history.identity("" if value == "default" else value)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"commits of this run are made as: {who}")


def cmd_sync(run: Run, args) -> None:
    from groundhog.core.sync import Sync, SyncError

    try:
        r = Sync(run).sync(sealed=not args.no_sealed)
    except SyncError as e:
        raise SystemExit(f"not synced: {e}")
    print(f"synced | attempts: {r['fetched']} new here, {r['pushed']} sent | "
          f"{r['measurements']} new measurements, {r['events']} new learnings events")
    if r["stage"]:
        print(f"working stage raised to {r['stage']}, as on the remote")
    print(f"{sum(1 for _ in run.history)} attempts in the record")


def cmd_new(run: Run, args) -> None:
    ws = run.start(parent=args.parent, producer=args.producer, name=args.name or "",
                   fresh=True if args.fresh else None)
    print(f"label {ws.label}")
    print(f"path  {ws.path}")
    if ws.fresh:
        print(f"fresh attempt: write {CORE_DIRECTION} before commit")


def cmd_open(run: Run, args) -> None:
    for ws in run.open_workspaces():
        held = f" | HELD: {first_line(ws.held, 80)}" if ws.held else ""
        print(f"{ws.label} | {ws.producer} | parent {ws.parent[:10] if ws.parent else '-'} | {ws.path}{held}")


def _ws(run: Run, label: Optional[str]):
    open_ws = run.open_workspaces()
    if label:
        found = [w for w in open_ws if w.label == label or w.label.endswith(label)]
    else:
        found = open_ws
    if len(found) != 1:
        raise SystemExit(f"{len(found)} open workspaces match {label!r}; give a label (ghg attempt open)")
    return found[0]


def cmd_draft(run: Run, args) -> None:
    outcomes = _ws(run, args.label).evaluate(args.through)
    print(outcomes_text(run, outcomes))
    if not all(o.ok for o in outcomes):
        raise SystemExit(1)


def cmd_note(run: Run, args) -> None:
    _ws(run, args.label).note(args.text)
    print("note recorded")


def cmd_direction(run: Run, args) -> None:
    _ws(run, args.label).declare_new_direction(args.reason)
    print(f"direction change declared; rewrite {CORE_DIRECTION}")


def cmd_commit(run: Run, args) -> None:
    ws = _ws(run, args.label)
    if args.strategy:
        ws.set_meta(strategy=args.strategy)
    a = (ws.commit(status=FAILED, failure=args.failed, name=args.name) if args.failed
         else ws.commit(name=args.name, measure=not args.no_measure))
    print(f"committed {a.short} {a.id[:10]} [{a.status}]" + (f" flags={','.join(a.flags)}" if a.flags else "")
          + (f" failure: {a.failure}" if a.failure else ""))
    if a.ok:
        print(ranking_text(run, 5))


def cmd_close(run: Run, args) -> None:
    ws = _ws(run, args.label)
    try:
        a = ws.close(name=args.name, measure=not args.no_measure)
    except GateError as e:
        raise SystemExit(f"not closed: {e}. Fix the files, or commit --failed, or abort.")
    print(f"closed {a.short} {a.id[:10]} [{a.status}]" + (f" flags={','.join(a.flags)}" if a.flags else ""))
    print(ranking_text(run, 5))


def cmd_resume(run: Run, args) -> None:
    from groundhog.agents import make_agent
    from groundhog.strategies.agent import AgentAttempt

    ws = _ws(run, args.label)
    meta = ws.state["meta"]
    stored = meta.get("backend")
    args.backend = args.backend or stored
    if not args.model and stored and args.backend == stored:
        args.model = meta.get("model")
    strategy = AgentAttempt(mode=meta.get("mode", "refine"))
    tiers = _thinking_store(run, args)
    out = strategy.resume(run.toolkit(agent=make_agent(args.backend, args.model), llm=tiers), ws.label,
                          {"timeout_s": args.minutes * 60})
    if isinstance(out, dict):
        print(f"still held {out['held']}: {out['reason']} | ${out['cost_usd']:.3f}")
    else:
        print(f"committed {out.short} {out.id[:10]} [{out.status}] {out.name}")
        print(ranking_text(run, 5))


def cmd_abort(run: Run, args) -> None:
    ws = _ws(run, args.label)
    ws.abort()
    print(f"aborted {ws.label}")


def cmd_loop(run: Run, args) -> None:
    from groundhog.agents import make_agent
    from groundhog.loop import loop
    from groundhog.strategies.agent import AgentAttempt

    tiers = _thinking_store(run, args)
    toolkit = run.toolkit(agent=make_agent(args.backend, args.model), llm=tiers)
    cap = {} if args.budget is None else {"budget_usd": args.budget}
    strategies = [(AgentAttempt(mode="refine", **cap), 3), (AgentAttempt(mode="fresh", **cap), 1),
                  (AgentAttempt(mode="cross", **cap), 1)]
    loop(run, toolkit, strategies, args.n, seed_strategy=AgentAttempt(mode="fresh", **cap),
         parallel=args.parallel, budget_usd=args.budget)


# -- parser -----------------------------------------------------------------

def cmd_backends(args) -> None:
    from groundhog.agents import BACKENDS, backend_class, default_backend, installed, make_llm

    found = installed()
    chosen = default_backend() if found or os.environ.get("GROUNDHOG_BACKEND") else None
    for name, (_, _, exe) in BACKENDS.items():
        if name not in found:
            print(f"  {name:<11} not installed ({exe} is not on PATH)")
            continue
        model = os.environ.get("GROUNDHOG_MODEL") or backend_class(name).model or "the CLI's default"
        line = f"{'*' if name == chosen else ' '} {name:<11} installed | model {model}"
        if args.check:
            r = make_llm(name).complete("Reply with the single word OK.")
            lines = [x.strip() for x in r.error.splitlines() if x.strip()]
            cause = next((x for x in lines if "rror" in x), lines[0] if lines else "no answer")
            line += " | " + ("answers" if r.text.strip() else f"FAILED: {cause[:200]}")
        print(line, flush=True)
    print("\n* = used when no --backend is given. Set GROUNDHOG_BACKEND / GROUNDHOG_MODEL to change it."
          + ("" if args.check else "\nRun `groundhog backends --check` to send each one a test prompt."))


def cmd_init(args) -> None:
    target = Path(args.dir)
    task_file = target / "task.py"
    if task_file.exists():
        raise SystemExit(f"{task_file} exists; not overwritten")
    target.mkdir(parents=True, exist_ok=True)
    starter = (Path(__file__).parent / "templates" / "task.py").read_text(encoding="utf-8")
    task_file.write_text(starter.replace("{name}", target.resolve().name), encoding="utf-8")
    if not (target / ".gitignore").exists():
        (target / ".gitignore").write_text(".groundhog/\ndata/\n__pycache__/\n", encoding="utf-8")
    print(f"wrote {task_file}: MNIST with 50 labeled images")
    print("It needs numpy and scikit-learn, and it downloads MNIST (15 MB) on first use.")
    print("next, with the agent you already use: tell it to run `groundhog guide setup`")
    print("next, with the agent loop:")
    if target != Path("."):
        print(f"  cd {target}")
    print("  groundhog backends --check     # which agent CLIs work here")
    print("  groundhog stage val            # rank attempts on the val stage")
    print("  groundhog loop 3               # a first attempt, then three more")
    print("  groundhog status")


GUIDES = {
    "setup": "set up a task: look at the machine, ask the user, write task.py, check it",
    "iterate": "make attempts by hand: new, measure, note, commit",
    "learnings": "build the idea graph with a sub-agent, when no backend is there",
    "loop": "run the agent loop: start small, read it, scale it",
    "sync": "share a run between PCs through a git remote",
}


def cmd_guide(args) -> None:
    if args.topic:
        safe_print((Path(__file__).parent / "guides" / f"{args.topic}.md").read_text(encoding="utf-8"))
        return
    print("Short how-to texts, for you or your agent:")
    for name, about in GUIDES.items():
        print(f"  groundhog guide {name:<10} {about}")


def _backend_args(s) -> None:
    s.add_argument("--backend", help="claude | copilot | codex | antigravity | opencode "
                                     "(default: $GROUNDHOG_BACKEND, else the first one installed)")
    s.add_argument("--model", help="model for the agent and the learnings (default: the backend's cheap default)")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="groundhog", description=__doc__.splitlines()[0])
    p.add_argument("--task", help="task file (default ./task.py or $GROUNDHOG_TASK)")
    p.add_argument("--run-dir", help="run dir (default: the task file's dir)")
    p.add_argument("--version", action="version", version=__import__("groundhog").__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="write a starter task.py")
    s.add_argument("dir", nargs="?", default=".")
    s.set_defaults(fn=cmd_init, no_run=True)
    s = sub.add_parser("guide", help="a short how-to, for you or your agent")
    s.add_argument("topic", nargs="?", choices=list(GUIDES))
    s.set_defaults(fn=cmd_guide, no_run=True)
    s = sub.add_parser("backends", help="the agent CLIs found on this machine")
    s.add_argument("--check", action="store_true", help="send each installed backend a test prompt")
    s.set_defaults(fn=cmd_backends, no_run=True)
    s = sub.add_parser("status", help="ranking, open workspaces, learnings")
    s.add_argument("-n", type=int, default=15)
    s.set_defaults(fn=cmd_status)
    sub.add_parser("attempts", help="list all attempts").set_defaults(fn=cmd_attempts)
    s = sub.add_parser("show", help="show an attempt, or one of its files")
    s.add_argument("ref")
    s.add_argument("file", nargs="?")
    s.set_defaults(fn=cmd_show)
    s = sub.add_parser("eval", help="measure an attempt (#seq / id), score a dir / .py file, or "
                                    "`unranked`: every attempt with no reading that counts on this PC")
    s.add_argument("target")
    s.add_argument("--through", help="last stage (default: the working stage)")
    s.add_argument("--final", action="store_true",
                   help="non-steering: may pass the working stage; test readings are sealed")
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("best", help="the leading attempt")
    s.add_argument("--stage")
    s.add_argument("--final", action="store_true", help="include sealed readings")
    s.set_defaults(fn=cmd_best)
    s = sub.add_parser("trunks", help="improvement chains")
    s.add_argument("--stage")
    s.set_defaults(fn=cmd_trunks)
    s = sub.add_parser("learnings", help="the idea graph: list | <key> | show <key> | search <words> | "
                                         "anchor <name> <text> | promote <idea> | update | rebuild [--full] | "
                                         "job | answer <job id> <file>")
    s.add_argument("op", nargs="?", default="list", help="one of the words above, or an idea key")
    s.add_argument("args", nargs="*")
    s.add_argument("--full", action="store_true", help="rebuild: link every attempt again, too")
    _backend_args(s)
    s.add_argument("--by", default="driver", help="anchor/promote: who sets it")
    s.set_defaults(fn=cmd_learnings)
    s = sub.add_parser("stage", help="show or raise the working stage")
    s.add_argument("stage", nargs="?")
    s.set_defaults(fn=cmd_stage)

    s = sub.add_parser("remote", help="show or set the git remote of the run's record")
    s.add_argument("url", nargs="?")
    s.set_defaults(fn=cmd_remote)
    s = sub.add_parser("identity", help="show or set the author of the run's commits on this PC")
    s.add_argument("who", nargs="?", help='"Name <mail>", `git` (this PC\'s git identity) or `default`')
    s.set_defaults(fn=cmd_identity)
    s = sub.add_parser("sync", help="fetch the record from the remote, merge, push")
    s.add_argument("--no-sealed", action="store_true", help="leave the test readings out")
    s.set_defaults(fn=cmd_sync)

    a = sub.add_parser("attempt", help="manual attempt steps").add_subparsers(dest="sub", required=True)
    s = a.add_parser("new", help="start an attempt")
    s.add_argument("--parent", help="parent attempt (#seq or id); none = fresh from the seed files")
    s.add_argument("--fresh", action="store_true", help="new core direction even with a parent")
    s.add_argument("--producer", default="manual")
    s.add_argument("--name")
    s.set_defaults(fn=cmd_new)
    a.add_parser("open", help="list open workspaces").set_defaults(fn=cmd_open)
    s = a.add_parser("eval", help="evaluate the draft in a workspace")
    s.add_argument("label", nargs="?")
    s.add_argument("--through")
    s.set_defaults(fn=cmd_draft)
    s = a.add_parser("note", help="report what the attempt tried, saw or thinks")
    s.add_argument("text")
    s.add_argument("--label")
    s.set_defaults(fn=cmd_note)
    s = a.add_parser("direction-change", help="declare a deliberate core-direction change")
    s.add_argument("reason")
    s.add_argument("--label")
    s.set_defaults(fn=cmd_direction)
    s = a.add_parser("commit", help="commit (gates run; a gate failure commits as failed)")
    s.add_argument("label", nargs="?")
    s.add_argument("--name")
    s.add_argument("--strategy", help="record which strategy made this attempt")
    s.add_argument("--failed", metavar="REASON", help="commit as failed")
    s.add_argument("--no-measure", action="store_true")
    s.set_defaults(fn=cmd_commit)
    s = a.add_parser("close", help="commit a held attempt as done if its files pass the gates")
    s.add_argument("label", nargs="?")
    s.add_argument("--name")
    s.add_argument("--no-measure", action="store_true")
    s.set_defaults(fn=cmd_close)
    s = a.add_parser("resume", help="continue a held agent attempt in its session")
    s.add_argument("label", nargs="?")
    _backend_args(s)
    s.add_argument("--minutes", type=float, default=30.0)
    s.set_defaults(fn=cmd_resume)
    s = a.add_parser("abort", help="discard an open attempt")
    s.add_argument("label", nargs="?")
    s.set_defaults(fn=cmd_abort)

    s = sub.add_parser("loop", help="agent loop: refine/fresh/cross rotation with an agent CLI")
    s.add_argument("n", type=int)
    s.add_argument("--parallel", type=int, default=1)
    _backend_args(s)
    s.add_argument("--budget", type=float, help="stop starting attempts above this spend (USD)")
    s.set_defaults(fn=cmd_loop)
    return p


def main(argv: Optional[list[str]] = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parser().parse_args(argv)
    try:
        if getattr(args, "no_run", False):
            args.fn(args)
        else:
            args.fn(open_run(args), args)
    except KeyError as e:
        raise SystemExit(str(e.args[0]))


if __name__ == "__main__":
    main()
