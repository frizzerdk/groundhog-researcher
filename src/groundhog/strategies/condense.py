"""Condense new attempt ledgers into the run's learnings. It makes no attempt.

The ledgers say what each attempt tried and saw. A learning is what the run
knows about how to do better at this task: which strategies and directions
pay, which ideas fail, what is still untried. Each learning cites the ledger
entries it rests on. A mark records how far the ledgers were read.
"""

from __future__ import annotations

import dataclasses
import json
import re
from contextlib import ExitStack
from typing import Any, Optional

from groundhog.base.history import Attempt
from groundhog.base.strategy import Config, Strategy, param
from groundhog.core.tools import first_line
from groundhog.core.util import file_lock
from groundhog.core.views import score_text

MARK = "condense"

SYSTEM = """\
You keep the learnings of an optimization run: short statements about how to
do better at the task, for the agents that make the next attempts. Base each
learning on the evidence you are given and cite it. Reply with JSON only."""

PROMPT = """\
# Task: {task}

{context}

## Current learnings
{learnings}

## New attempts since the last pass
Scores are at stage `{stage}`; higher is better. Draft scores are noisy.

{attempts}

## Your job
Update the learnings with what these new attempts show. A learning is one of:
- what pays: a strategy, direction or idea that improved the score, with the size of the gain
- what fails: an idea that did not help or broke the candidate, and how
- what is open: a promising idea not yet tried, or a resource not yet used
Rules:
- One fact per learning, at most 2 sentences. Give numbers where the evidence has them.
- Add a learning only if the new attempts support it. Do not repeat a current learning.
- Revise a current learning when new evidence changes it (stronger, weaker, a new number).
- Retract a current learning when new evidence contradicts it.
- Keep at most {max_learnings} learnings in total: merge close ones by revising one and retracting the others.
- Cite each claim as {{"attempt": "#7", "entry": 3}} (the ledger entry number), or {{"attempt": "#7"}}.
Reply with one JSON object and nothing else:
{{"add": [{{"text": "...", "cites": [...]}}],
  "revise": [{{"id": "L...", "text": "...", "cites": [...], "reason": "..."}}],
  "retract": [{{"id": "L...", "reason": "..."}}]}}
"""


@dataclasses.dataclass
class CondenseConfig(Config):
    min_new: int = param(3, "skip the pass until this many attempts are new since the last one")
    max_attempts: int = param(12, "most new attempts read in one pass; the oldest go first")
    max_learnings: int = param(30, "target size of the learnings set")
    ledger_chars: int = param(3000, "ledger text kept per attempt")


class Condense(Strategy):
    Config = CondenseConfig

    def __call__(self, toolkit: Any, config: Optional[CondenseConfig] = None) -> Optional[dict]:
        cfg = self.config.merged(config)
        run = toolkit.run
        llm = self.llm(toolkit)
        if llm is None:
            return None
        with ExitStack() as stack:
            try:
                stack.enter_context(file_lock(run.learnings.path.with_suffix(".condense.lock"), timeout_s=0))
            except TimeoutError:
                return None
            new = self.new_attempts(run, cfg)
            if len(new) < cfg.min_new:
                return None
            reply = llm.complete(self.prompt(run, new, cfg), SYSTEM)
            ops = self.parse(reply.text) if not reply.error else None
            applied = self.apply(run, ops) if ops is not None else {}
            run.learnings.mark(MARK, through=new[-1].seq, attempts=[a.seq for a in new],
                               applied=applied, cost_usd=reply.cost_usd,
                               error=reply.error or ("" if ops is not None else "unparsed reply"))
            return {"through": new[-1].seq, "applied": applied, "cost_usd": reply.cost_usd}

    @property
    def name(self) -> str:
        return "condense"

    # -- steps ----------------------------------------------------------------

    def llm(self, toolkit: Any):
        return getattr(toolkit, "llm", None)

    def new_attempts(self, run, cfg: CondenseConfig) -> list[Attempt]:
        mark = run.learnings.last_mark(MARK)
        after = mark.get("through", 0) if mark else 0
        return sorted((a for a in run.history if a.seq > after), key=lambda a: a.seq)[: cfg.max_attempts]

    def prompt(self, run, new: list[Attempt], cfg: CondenseConfig) -> str:
        stage = run.working_stage
        scores = run.views().scores(stage)
        return PROMPT.format(task=run.task.name, context=run.task.context.strip(),
                             learnings=run.learnings.render(), stage=stage,
                             attempts="\n\n".join(self.attempt_block(run, a, scores, cfg) for a in new),
                             max_learnings=cfg.max_learnings)

    def attempt_block(self, run, a: Attempt, scores, cfg: CondenseConfig) -> str:
        parent = run.history.get(a.parent).short if a.parent else "-"
        score = score_text(scores[a.id].score) if a.id in scores else "-"
        head = (f"### {a.short} {a.name} | {a.producer} | parent {parent} | {a.status} | score {score}"
                + (f"\nfailure: {first_line(a.failure, 200)}" if a.failure else "")
                + f"\ndirection: {first_line(a.core_direction, 200)}")
        try:
            entries = [json.loads(line) for line in
                       run.history.read(a.id, ".attempt/ledger.jsonl").decode("utf-8").splitlines() if line.strip()]
        except FileNotFoundError:
            entries = []
        ledger = "\n".join(f"{e['n']}. {e['kind']}: {e['text']}" for e in entries)
        return head + "\n" + (ledger[: cfg.ledger_chars] or "(no ledger)")

    def parse(self, text: str) -> Optional[dict]:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            ops = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
        return ops if isinstance(ops, dict) else None

    def apply(self, run, ops: dict) -> dict:
        store = run.learnings
        known = {l.id for l in store.current()}
        done = {"add": 0, "revise": 0, "retract": 0}
        for op in ops.get("retract") or []:
            if op.get("id") in known:
                store.retract(op["id"], str(op.get("reason", "")), by=self.name)
                known.discard(op["id"])
                done["retract"] += 1
        for op in ops.get("revise") or []:
            if op.get("id") in known and op.get("text"):
                store.revise(op["id"], str(op["text"]), _cites(op), by=self.name, reason=str(op.get("reason", "")))
                done["revise"] += 1
        for op in ops.get("add") or []:
            if op.get("text"):
                store.add(str(op["text"]), _cites(op), by=self.name)
                done["add"] += 1
        return done


def _cites(op: dict) -> list[dict]:
    return [c for c in op.get("cites") or [] if isinstance(c, dict)]
