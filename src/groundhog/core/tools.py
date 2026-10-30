"""Host-side tools an attempt-maker can call while it works. Each reads through
the referee, so caps and sealing hold no matter who calls.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Optional

from groundhog.base.agent import AgentTool
from groundhog.core.views import score_text

if TYPE_CHECKING:
    from groundhog.core.run import Run, Workspace


def first_line(text: str, width: int = 90) -> str:
    line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    return line if len(line) <= width else line[: width - 3] + "..."


def outcomes_text(run: "Run", outcomes) -> str:
    lines = []
    for o in outcomes:
        stage = run.task.stage(o.stage)
        vals = ", ".join(f"{k}={_fmt(r.value)}" for k, r in o.readings.items())
        if o.errors:
            lines.append(f"[{o.stage}] FAILED: {o.errors[0][:600]}")
            if len(o.errors) > 1:
                lines.append(o.errors[1][-1500:])
        else:
            score = stage.scorer(dict((k, r.value) for k, r in o.readings.items()))
            lines.append(f"[{o.stage}] score={score_text(score)} | {vals} | {o.seconds:.1f}s")
    return "\n".join(lines) or "(no stages ran)"


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.5g}"
    s = str(v)
    return s if len(s) < 80 else s[:77] + "..."


def ranking_text(run: "Run", limit: int = 15, stage: Optional[str] = None) -> str:
    stage = stage or run.working_stage
    views = run.views()
    rows = views.ranking(stage)
    if not rows:
        return f"(no scored attempts at stage {stage})"
    out = [f"stage {stage}: rank | attempt | score (spread, n) | name | direction"]
    for i, (a, s) in enumerate(rows[:limit]):
        out.append(f"{i + 1:>3} | {a.short} {a.id[:7]} | {score_text(s.score)} "
                   f"(+-{s.spread:.2g}, n={s.n}) | {a.name} | {first_line(a.core_direction, 60)}")
    return "\n".join(out)


def attempt_text(run: "Run", ref: str) -> str:
    a = run.history.get(ref)
    views = run.views()
    lines = [f"#{a.seq} {a.id[:10]} {a.name} [{a.status}] parent={a.parent[:10] if a.parent else '-'}",
             f"producer: {a.producer}  flags: {', '.join(a.flags) or '-'}"]
    if a.failure:
        lines.append(f"failure: {a.failure}")
    lines.append("core direction:\n  " + (a.core_direction or "(none)").replace("\n", "\n  "))
    for m in run.store.for_attempt(a.id, include_sealed=views.include_sealed):
        vals = ", ".join(f"{k}={_fmt(v)}" for k, v in m.values().items())
        lines.append(f"measurement {m.id} [{m.stage}] {'ok' if m.ok else 'FAILED: ' + m.errors[0][:200]} {vals}")
    notes = _notes(run, a.id)
    if notes:
        lines.append("notes:\n" + "\n".join(f"- {n}" for n in notes))
    files = [f for f in run.history.files(a.id) if not f.startswith(".attempt/")]
    lines.append("files: " + _files_text(files))
    return "\n".join(lines)


def _files_text(files: list[str], limit: int = 40) -> str:
    """Folders count their files, so an attempt with thousands of files stays one short line."""
    groups: dict[str, int] = {}
    for f in files:
        top = f.split("/", 1)[0] + "/" if "/" in f else f
        groups[top] = groups.get(top, 0) + 1
    shown = [f"{g} ({n} files)" if g.endswith("/") else g for g, n in list(groups.items())[:limit]]
    if len(groups) > limit:
        shown.append(f"... {len(groups) - limit} more")
    return ", ".join(shown)


def _notes(run: "Run", attempt: str) -> list[str]:
    out = []
    for rel, kind in ((".attempt/log.jsonl", "note"), (".attempt/ledger.jsonl", None)):
        try:
            raw = run.history.read(attempt, rel).decode("utf-8")
        except FileNotFoundError:
            continue
        for line in raw.splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if kind is None:
                out.append(f"{e.get('kind')}: {e.get('text', '')}")
            elif e.get("kind") == kind:
                out.append((e.get("payload") or {}).get("text", ""))
    return out


def attempt_tools(run: "Run", ws: "Workspace") -> list[AgentTool]:
    def eval_(args):
        through = args[0] if args else None
        return outcomes_text(run, ws.evaluate(through))

    def attempts(args):
        return ranking_text(run, int(args[0]) if args else 15)

    def show(args):
        if not args:
            return "usage: show <attempt> [file]"
        if len(args) > 1:
            return run.history.read(args[0], args[1]).decode("utf-8", errors="replace")
        return attempt_text(run, args[0])

    def learnings(args):
        if args and args[0] == "search":
            return str(run.learnings.search(" ".join(args[1:])))
        return str(run.learnings.get(args[0] if args else None))

    def note(args):
        if not args:
            return 'usage: note "<what you tried, saw or think>"'
        ws.note(" ".join(args))
        return "note recorded"

    def direction_change(args):
        if not args:
            return "usage: direction-change <reason>"
        ws.declare_new_direction(" ".join(args))
        return "direction change declared; write the new core_direction.md"

    return [
        AgentTool("eval", "evaluate your current files on the ladder (up to the working stage)",
                  "eval [stage]", eval_),
        AgentTool("attempts", "list the best attempts so far with scores", "attempts [n]", attempts),
        AgentTool("show", "show one attempt (direction, measurements, notes) or one of its files",
                  "show <attempt> [file]", show),
        AgentTool("learnings", "the run's learnings: the idea map, one idea with its evidence, or a search",
                  "learnings [idea | search <words>]", learnings),
        AgentTool("note", "report what this attempt tried, saw or thinks (facts, with numbers)",
                  'note "<text>"', note),
        AgentTool("direction-change", "declare that you deliberately change the core direction",
                  'direction-change "<reason>"', direction_change),
    ]
