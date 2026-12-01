"""One CLI-agent session makes one attempt: select a prior, open a workspace,
let the agent work with the attempt tools, let it write its notes, commit.
The run's learnings store derives what the notes show. A session that stops early (timeout, crash) leaves the attempt open,
with its session id: close it, resume it (`resume`), or abort it.

Modes:
  refine  build on a selected prior; keep its core direction
  fresh   start from the seed files with a new core direction
  cross   build on a prior, with a second attempt from another family to read

Exposure sets what the agent sees of the run, apart from the files its mode gives it:
  full    the leaderboard, the learnings map and the run tools (attempts, show, learnings)
  blind   none of these, so repeated sessions find ideas without the run's bias.
          The local sandbox does not confine the shell, so a blind agent is only told
          not to read the rest of the run.
"""

from __future__ import annotations

import dataclasses
import random
import shutil
import uuid
from pathlib import Path
from typing import Any, Optional, Union

from groundhog.agents import backend_name
from groundhog.base.agent import AgentEvent, AgentResult, AgentSpec
from groundhog.base.history import DONE, FAILED, Attempt
from groundhog.base.learnings import GraphLearnings
from groundhog.base.strategy import Config, Strategy, param
from groundhog.core.run import CORE_DIRECTION, Workspace
from groundhog.core.select import RankWeighted
from groundhog.core.tools import attempt_text, attempt_tools, first_line, ranking_text


@dataclasses.dataclass
class AgentConfig(Config):
    mode: str = param("refine", "refine | fresh | cross")
    model: Optional[str] = param(None, "agent model; None uses the backend default")
    effort: Optional[str] = param(None, "agent effort level")
    timeout_s: float = param(1800.0, "wall-clock limit for the work session")
    budget_usd: Optional[float] = param(None, "API-equivalent spend limit per session")
    rounds: int = param(3, "work rounds per session; each later round resumes it to try another idea")
    reflect: bool = param(True, "resume the session once to write notes")
    max_families: int = param(8, "how many existing directions a fresh attempt is shown")
    exposure: str = param("full", "full | blind: what the agent sees of the run (see the module doc)")
    on_failure: str = param("open", "open: hold a stopped session's attempt for close or resume | commit: commit it as failed")


WORK = """\
# Task: {task}

{context}

## Your job
{job}

## Rules
- The candidate is these files in your workspace: {candidate}. Everything else you write is kept as an artifact.
- `{core}` holds the core direction: the one idea this line of attempts follows, in 1-5 lines.
- Use the `eval` tool to measure your work. It runs the evaluation ladder up to the working stage `{stage}`. Draft scores are noisy; small differences may not be real.
- Use `note "..."` to report what you tried, what you saw and what you think, as you go. Report facts with numbers.
{run_rules}- Use the session: try several ideas in turn, measure each, keep the best version in the workspace.
  Stop when you run out of promising ideas, not after the first improvement.
- You have about {minutes} minutes. At the limit the session is killed and the attempt fails.
  Write a valid candidate early. Make long computations save their best result into the
  candidate files as they run. Do not start a job that cannot finish in the time left.
- Do not stop to ask questions. When done, finish with a short summary.
"""

AGAIN = """\
Round {round} of {rounds}. Try one more idea that could beat your best result so far.
Measure it with `eval`. If it is worse, restore your best version. Report it with `note`.
Finish with a short summary.
"""

RESUME = """Your last session on this attempt stopped before the attempt was committed: {reason}.
Continue in the same workspace. First make sure the candidate files hold a valid
candidate and measure it with `eval`. Then improve it if time allows.
You have about {minutes} minutes. Finish with a short summary.
"""

FULL_RULES = "- Use `learnings` to read what the run knows: `learnings <idea>` shows one idea with its evidence.\n"
BLIND_RULES = ("- Work only from the task, your workspace and the files this job names. "
               "Do not read other directories of the run.\n")
RUN_TOOLS = ("attempts", "show", "learnings")


REFLECT = """\
Before this attempt is committed: report what this attempt tried, what you saw and what you
think, with `note "..."`. One note per idea you tried, with its numbers. Report facts about this
attempt; do not give advice. Then reply with only a short name for this attempt,
at most 8 words with no label in front: the change and its effect,
for example `HOG features + logistic regression: val 0.77`.
"""


class AgentAttempt(Strategy):
    Config = AgentConfig

    def __call__(self, toolkit: Any, config: Optional[AgentConfig] = None) -> Union[Attempt, dict]:
        cfg = self.config.merged(config)
        run = toolkit.run
        prior, other = self.select(toolkit, cfg)
        ws = self.open(run, prior, other, cfg)
        refs = self.references(run, ws, other)
        try:
            result = self.work(toolkit, ws, prior, other, refs, cfg)
            for k in range(2, cfg.rounds + 1):
                if not (result.ok and result.session_id):
                    break
                result = self.again(toolkit, ws, result, refs, cfg, k)
            return self.wrap_up(toolkit, ws, result, refs, cfg)
        except Exception as e:
            return self.stopped(ws, f"{type(e).__name__}: {e}", cfg)
        finally:
            for r in refs:
                shutil.rmtree(r, ignore_errors=True)

    def resume(self, toolkit: Any, label: str, config: Optional[AgentConfig] = None) -> Union[Attempt, dict]:
        """Continue a held attempt: the same workspace, its agent session resumed."""
        cfg = self.config.merged(config)
        run = toolkit.run
        ws = run.workspace(label)
        other = run.history.get(ws.state["meta"]["other"]) if ws.state["meta"].get("other") else None
        refs = self.references(run, ws, other)
        try:
            session = ws.state["meta"].get("session_id")
            if session:
                prompt = RESUME.format(reason=ws.held or "unknown", minutes=round(cfg.timeout_s / 60))
                ws.log.log("user", {"text": prompt})
                result = toolkit.agent.run(self.spec(toolkit, ws, prompt, refs, cfg,
                                                     session_id=session, resume=True))
                ws.log.log("agent_done", {"ok": result.ok, "error": result.error, "turns": result.turns,
                                          "seconds": round(result.seconds, 1), "session_id": result.session_id,
                                          "resumed": True})
            else:
                prior = run.history.get(ws.parent) if ws.parent else None
                result = self.work(toolkit, ws, prior, other, refs, cfg)
            return self.wrap_up(toolkit, ws, result, refs, cfg)
        except Exception as e:
            return self.stopped(ws, f"{type(e).__name__}: {e}", cfg)
        finally:
            for r in refs:
                shutil.rmtree(r, ignore_errors=True)

    @property
    def name(self) -> str:
        return f"agent-{self.config.mode}"

    # -- steps ----------------------------------------------------------------

    def select(self, toolkit: Any, cfg: AgentConfig) -> tuple[Optional[Attempt], Optional[Attempt]]:
        run = toolkit.run
        rng = getattr(toolkit, "rng", None) or random.Random()
        policy = getattr(toolkit, "select", None) or RankWeighted()
        if cfg.mode == "fresh":
            return None, None
        prior = policy.pick(run.views(), run.working_stage, rng)
        if prior is None or cfg.mode != "cross":
            return prior, None
        views = run.views()
        mine = views.family_root(prior).id
        others = [a for a, _ in views.ranking(run.working_stage) if views.family_root(a).id != mine]
        return prior, (others[0] if others else None)

    def open(self, run, prior: Optional[Attempt], other: Optional[Attempt], cfg: AgentConfig) -> Workspace:
        meta = {"mode": cfg.mode, "strategy": f"agent-{cfg.mode}", "exposure": cfg.exposure}
        if other is not None:
            meta["other"] = other.id
        return run.start(parent=prior.id if prior else None, producer=f"agent-{cfg.mode}",
                         fresh=prior is None, meta=meta)

    def references(self, run, ws: Workspace, other: Optional[Attempt]) -> list[Path]:
        if other is None:
            return []
        ref = run.root / "tmp" / f"ref-{ws.label}" / f"attempt-{other.seq}"
        run.history.materialize(other.id, ref)
        return [ref]

    def job(self, run, ws: Workspace, prior: Optional[Attempt], other: Optional[Attempt],
            refs: list[Path], cfg: AgentConfig) -> str:
        if prior is None and blind(cfg):
            return (f"Start a NEW approach from the seed files.\n"
                    f"First write `{CORE_DIRECTION}` with your direction, then implement it and improve it.\n"
                    f"Write the idea only, in 1-3 lines: no parameter values or tuning details. Later "
                    f"attempts keep this text unchanged while they tune the details.")
        if prior is None:
            families = run.views().families()
            dirs = [run.history.get(root).core_direction for root in list(families)[: cfg.max_families]]
            dirs = [f"- {first_line(d, 120)}" for d in dirs if d.strip()]
            seen = ("Directions already explored (pick a clearly different one):\n" + "\n".join(dirs)
                    if dirs else "No attempts exist yet.")
            return (f"Start a NEW approach from the seed files. {seen}\n"
                    f"First write `{CORE_DIRECTION}` with your direction, then implement it and improve it.\n"
                    f"Write the idea only, in 1-3 lines: no parameter values or tuning details. Later "
                    f"attempts keep this text unchanged while they tune the details.")
        text = (f"Improve on attempt {prior.short}. Your workspace holds its files.\n\n"
                f"{attempt_text(run, prior.id)}\n\nKeep its core direction: do not edit `{CORE_DIRECTION}`, "
                f"even when its details no longer match your code (put the details in your summary). "
                f"Only if you change the idea itself, run `direction-change \"<reason>\"` and then "
                f"rewrite `{CORE_DIRECTION}`.")
        if other is not None and refs:
            text += (f"\n\nFor ideas, read attempt {other.short} from another direction at {refs[0]} "
                     f"(read only):\n{first_line(other.core_direction, 200)}")
        return text

    def goal(self, run, ws: Workspace, job: str, cfg: AgentConfig) -> str:
        work = WORK.format(task=run.task.name, context=run.task.context.strip(), job=job,
                           candidate=", ".join(run.task.candidate), core=CORE_DIRECTION,
                           stage=run.working_stage, minutes=round(cfg.timeout_s / 60),
                           run_rules=BLIND_RULES if blind(cfg) else FULL_RULES)
        if blind(cfg):
            return work
        board = ranking_text(run, 8)
        learn = str(run.learnings.get())
        prior = run.history.get(ws.parent) if ws.parent else None
        if prior is not None and isinstance(run.learnings, GraphLearnings):
            node = run.learnings.node(prior.id)
            ideas = {n.key: n for n in node.neighbors("link")} if node else {}
            if ideas:
                learn += f"\n\nIdeas attempt {prior.short} used:\n" + "\n".join(
                    f"- [{n.key}] {n.fields.get('name', '')}: {first_line(n.fields.get('learning') or n.text, 200)}"
                    for n in ideas.values())
        return work + f"\n## Leaderboard\n{board}\n\n## Learnings\n{learn}\n"

    def spec(self, toolkit: Any, ws: Workspace, goal: str, refs: list[Path], cfg: AgentConfig,
             session_id: Optional[str] = None, resume: bool = False) -> AgentSpec:
        tools = attempt_tools(toolkit.run, ws)
        if blind(cfg):
            tools = [t for t in tools if t.name not in RUN_TOOLS]
        return AgentSpec(goal=goal, workspace=ws.path, readable=refs, tools=tools, model=cfg.model, effort=cfg.effort,
                         budget_usd=cfg.budget_usd, timeout_s=cfg.timeout_s,
                         session_id=session_id, resume=resume, on_event=self.recorder(ws))

    def recorder(self, ws: Workspace):
        def on_event(e: AgentEvent) -> None:
            ws.log.log(e.kind, dict(e.payload), cost_usd=e.cost_usd)
        return on_event

    def work(self, toolkit: Any, ws: Workspace, prior, other, refs, cfg: AgentConfig) -> AgentResult:
        goal = self.goal(toolkit.run, ws, self.job(toolkit.run, ws, prior, other, refs, cfg), cfg)
        ws.log.log("user", {"text": goal})
        session = str(uuid.uuid4())
        ws.set_meta(session_id=session, backend=backend_name(toolkit.agent),
                    model=cfg.model or getattr(toolkit.agent, "model", None))
        result = toolkit.agent.run(self.spec(toolkit, ws, goal, refs, cfg, session_id=session))
        if result.session_id and result.session_id != session:
            ws.set_meta(session_id=result.session_id)
        ws.log.log("agent_done", {"ok": result.ok, "error": result.error, "turns": result.turns,
                                  "seconds": round(result.seconds, 1), "session_id": result.session_id})
        return result

    def again(self, toolkit: Any, ws: Workspace, result: AgentResult, refs, cfg: AgentConfig,
              k: int) -> AgentResult:
        prompt = AGAIN.format(round=k, rounds=cfg.rounds)
        ws.log.log("user", {"text": prompt})
        r = toolkit.agent.run(self.spec(toolkit, ws, prompt, refs, cfg,
                                        session_id=result.session_id, resume=True))
        ws.log.log("agent_done", {"ok": r.ok, "error": r.error, "turns": r.turns, "round": k,
                                  "seconds": round(r.seconds, 1), "session_id": r.session_id})
        return r if r.ok else result

    def reflect(self, toolkit: Any, ws: Workspace, result: AgentResult, refs, cfg: AgentConfig) -> str:
        ws.log.log("user", {"text": REFLECT})
        short = dataclasses.replace(cfg, timeout_s=min(cfg.timeout_s, 300.0))
        r = toolkit.agent.run(self.spec(toolkit, ws, REFLECT, refs, short,
                                        session_id=result.session_id, resume=True))
        ws.log.log("reflect_done", {"ok": r.ok, "text": r.text[:500], "error": r.error})
        return r.text if r.ok else ""

    def wrap_up(self, toolkit: Any, ws: Workspace, result: AgentResult, refs,
                cfg: AgentConfig) -> Union[Attempt, dict]:
        if not result.ok:
            return self.stopped(ws, f"agent: {result.error[:300]}", cfg)
        summary = result.text
        if cfg.reflect and result.session_id:
            summary = self.reflect(toolkit, ws, result, refs, cfg) or summary
        name = first_line(summary, 60) or first_line(ws.core_direction(), 60) or ws.producer
        return ws.commit(status=DONE, name=name)

    def stopped(self, ws: Workspace, reason: str, cfg: AgentConfig) -> Union[Attempt, dict]:
        ws.log.log("error", {"error": reason})
        if cfg.on_failure == "commit":
            return ws.commit(status=FAILED, failure=reason, name=first_line(ws.core_direction(), 60) or None)
        ws.hold(reason)
        return {"held": ws.label, "reason": reason, "cost_usd": ws.log.total_cost()}


def blind(cfg: AgentConfig) -> bool:
    if cfg.exposure not in ("full", "blind"):
        raise ValueError(f"unknown exposure {cfg.exposure!r}: full | blind")
    return cfg.exposure == "blind"
