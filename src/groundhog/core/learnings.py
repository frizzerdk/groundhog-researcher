"""The idea graph: the default learnings store.

Nodes are attempts and ideas. A link joins an attempt to an idea it used: what
it did with the idea, what happened, and what the attempt thought (reported
speech). Each idea has one current learning, written from all of its links;
older versions stay in the file. Anchors are ideas a driver set. Only drivers
write them, and no rebuild removes them.

The store derives its own content. `add_attempt` records the attempt node at
commit. `update` runs two passes on the LLM tiers it names: Link (attempt ->
idea links) on attempts not yet linked, then Conclude on each idea whose links
changed since its last learning. Everything except anchors can be torn down
and derived again (`rebuild`).

Files: anchors.jsonl (driver events) and derived.jsonl (all other events, each
with its writer in `by`).
"""

from __future__ import annotations

import dataclasses
import json
import re
import statistics
import uuid
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Sequence

from groundhog.base.agent import LLMResult
from groundhog.base.history import Attempt
from groundhog.base.learnings import Edge, GraphLearnings, Node, View
from groundhog.base.strategy import Config, param
from groundhog.core.githistory import RECORD_DIR
from groundhog.core.records import _read_jsonl
from groundhog.core.util import append_line, file_lock, now_iso
from groundhog.core.views import score_text

if TYPE_CHECKING:
    from groundhog.core.run import Run

EMPTY = "(no learnings yet)"

LINK_SYSTEM = """\
You index the attempts of an optimization run. You read the report of one
attempt and link it to the ideas it used. You report what the attempt says and
what its measurements show; you do not judge the ideas. Reply with JSON only."""

LINK_PROMPT = """\
# Task: {task}

{context}

## Known ideas
{ideas}

## The attempt
{attempt}

## Your job
List the ideas this attempt used: the approaches, techniques and design choices
that make up its candidate, or that it tried and dropped. Usually 1 to 4 ideas.
- Use a known idea when the attempt used that idea, even with other settings.
  Make a new idea only when no known idea fits. An idea is a reusable approach,
  such as "random-shift data augmentation" or "greedy shelf packing", not a
  parameter value.
- did: what the attempt did with the idea, with its key settings. 1-2 sentences.
- result: what happened, with the numbers in the report (scores, times, errors).
  Write "not measured" when the report gives no result for it.
- thought: what the attempt itself said about the idea, in reported speech
  ("The attempt thought ..."). Empty when it said nothing.
- cites: measurement ids from the report that support the result, or [].
Reply with one JSON object and nothing else:
{{"links": [{{"idea": "<known idea key> or new", "name": "short name, new ideas only",
  "text": "what the idea is in one sentence, new ideas only", "did": "...",
  "result": "...", "thought": "...", "cites": []}}]}}
"""

CONCLUDE_SYSTEM = """\
You write the learnings of an optimization run for the agents that make the
next attempts. You read all the evidence about one idea and say what it shows.
Base every claim on the evidence and cite it. Reply with JSON only."""

CONCLUDE_PROMPT = """\
# Task: {task}
Scores are at stage `{stage}`; higher is better. The best score in the run is
{run_best}. Draft scores are noisy: small differences may not be real.

## Idea {key}: {name}
{text}{anchor}

## Counts (computed from the links)
{counts}

## All links to this idea
{links}

## Your job
Write the learning for this idea, for an agent that decides what to try next.
- Say whether the idea pays, by how much, and with which settings. Give numbers.
- Say what failed or broke with it, and what is still untried or unclear.
- 2 to 5 sentences. Cite attempts as #seq.
- verdict: pays (clear gains), mixed, fails (no gain, or it broke things), or
  open (too little evidence).
Reply with one JSON object and nothing else:
{{"learning": "...", "verdict": "pays|mixed|fails|open"}}
"""


@dataclasses.dataclass
class IdeaGraphConfig(Config):
    link_tier: str = param("cheap", "LLM tier of the Link pass")
    conclude_tier: str = param("default", "LLM tier of the Conclude pass")
    link_batch: int = param(8, "most attempts linked in one update")
    conclude_batch: int = param(12, "most ideas concluded in one update")
    digest_chars: int = param(7000, "attempt report text given to Link")
    context_chars: int = param(3000, "task context given to Link")
    links_chars: int = param(14000, "link text given to Conclude for one idea")
    map_ideas: int = param(30, "ideas shown in the map")


@dataclass
class _State:
    attempts: dict = field(default_factory=dict)
    ideas: dict = field(default_factory=dict)
    anchors: dict = field(default_factory=dict)
    links: dict = field(default_factory=dict)
    linked: dict = field(default_factory=dict)
    learnings: dict = field(default_factory=dict)
    concluded: dict = field(default_factory=dict)
    versions: Counter = field(default_factory=Counter)
    notes: dict = field(default_factory=dict)

    def idea(self, key: str) -> Optional[dict]:
        base = self.ideas.get(key)
        anchor = self.anchors.get(key)
        if anchor is None:
            return base
        return {**(base or {}), **anchor, "anchor": True}

    def all_ideas(self) -> dict:
        return {k: self.idea(k) for k in {**self.ideas, **self.anchors}}

    def links_of(self, key: str) -> list[dict]:
        return [l for l in self.links.values() if l["idea"] == key or l["attempt"] == key]

    def stale(self, key: str) -> bool:
        read = frozenset(l["key"] for l in self.links.values() if l["idea"] == key)
        return bool(read) and self.concluded.get(key) != read


class IdeaGraph(GraphLearnings):
    Config = IdeaGraphConfig

    def __init__(self, run: "Run", llm: Any = None, config: Optional[IdeaGraphConfig] = None,
                 **overrides: Any):
        self.run = run
        self.llm = llm
        self.config = (config or IdeaGraphConfig()).merged(overrides or None)
        self.root = run.root / "learnings"
        self.anchors_path = self.root / "anchors.jsonl"
        self.path = self.root / "derived.jsonl"

    # -- state ----------------------------------------------------------------

    def _state(self) -> _State:
        st = _State()
        for e in _read_jsonl(self.anchors_path):
            if e.get("op") == "anchor":
                st.anchors[e["key"]] = e
        for e in _read_jsonl(self.path):
            op = e.get("op")
            if op == "attempt":
                st.attempts[e["key"]] = e
            elif op == "idea":
                st.ideas[e["key"]] = e
            elif op == "link":
                st.links[e["key"]] = e
            elif op == "linked":
                st.linked[e["attempt"]] = e
            elif op in ("learning", "conclude_failed"):
                st.concluded[e["idea"]] = frozenset(e.get("read", ()))
                if op == "learning":
                    st.learnings[e["idea"]] = e
                    st.versions[e["idea"]] += 1
            elif op == "note":
                st.notes[e["key"]] = e
        return st

    def _write(self, event: dict) -> dict:
        if event.get("op") in ("idea", "note") and event["key"] in self._state().anchors:
            raise PermissionError(f"{event['key']} is an anchor; only a driver writes anchors")
        event = {"at": now_iso(), **event}
        append_line(self.path, json.dumps(event, default=repr))
        return event

    def _check_cites(self, cites: Sequence[str]) -> list[str]:
        sealed = [c for c in cites if self.run.is_sealed_measurement(c)]
        if sealed:
            raise PermissionError(f"learnings may not cite sealed measurements: {sealed}")
        return list(cites)

    def _resolve(self, st: _State, key: str) -> Optional[str]:
        key = key.strip()
        if key in st.attempts or st.idea(key) or key in st.notes:
            return key
        try:
            a = self.run.history.get(key)
        except (KeyError, ValueError):
            return None
        return a.id if a.id in st.attempts else None

    # -- Learnings ------------------------------------------------------------

    def get(self, key: Optional[str] = None) -> View:
        st = self._state()
        if key is None:
            return self._map(st)
        k = self._resolve(st, key)
        if k is None:
            return View(f"no learnings item {key!r}")
        if k in st.attempts:
            return self._attempt_view(st, k)
        if k in st.notes:
            n = st.notes[k]
            return View(f"[{k}] note by {n.get('by') or '-'}"
                        + (f" about {n['about']}" if n.get("about") else "") + f":\n{n['text']}", [k])
        return self._idea_view(st, k)

    def search(self, text: str, limit: int = 10) -> View:
        st = self._state()
        words = {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}
        if not words:
            return View("usage: learnings search <words>")
        hits = []
        for k, idea in st.all_ideas().items():
            learning = (st.learnings.get(k) or {}).get("text", "")
            body = " ".join([idea.get("name", ""), idea.get("text", ""), learning] +
                            [f"{l['did']} {l['result']}" for l in st.links_of(k)]).lower()
            score = sum(body.count(w) for w in words)
            if score:
                hits.append((score, k))
        for k, n in st.notes.items():
            score = sum(n["text"].lower().count(w) for w in words)
            if score:
                hits.append((score, k))
        hits.sort(reverse=True)
        keys = [k for _, k in hits[:limit]]
        if not keys:
            return View(f"no learnings match {text!r}")
        lines = [self._note_line(st.notes[k]) if k in st.notes else self._idea_line(st, k, self._scores())
                 for k in keys]
        return View("\n".join(lines), keys)

    def add(self, text: str, about: Optional[str] = None, cites: Sequence[str] = (), by: str = "") -> str:
        cites = self._check_cites(cites)
        if about is not None and self._resolve(self._state(), about) is None:
            raise KeyError(f"no learnings item {about!r}")
        key = "N-" + uuid.uuid4().hex[:6]
        self._write({"op": "note", "key": key, "about": about, "text": text, "cites": cites, "by": by})
        return key

    def add_attempt(self, attempt: Attempt) -> None:
        parent = self.run.history.get(attempt.parent).seq if attempt.parent else None
        self._write({"op": "attempt", "key": attempt.id, "seq": attempt.seq, "name": attempt.name,
                     "status": attempt.status, "producer": attempt.producer, "parent": attempt.parent,
                     "parent_seq": parent, "by": "store"})

    def update(self) -> float:
        if self.llm is None:
            return 0.0
        with ExitStack() as stack:
            try:
                stack.enter_context(file_lock(self.root / "update.lock", timeout_s=0, stale_s=3600))
            except TimeoutError:
                return 0.0
            cost = 0.0
            for key in self.backlog()[0][: self.config.link_batch]:
                cost += self._link(key)
            for key in self.backlog()[1][: self.config.conclude_batch]:
                cost += self._conclude(key)
            return cost

    def job(self) -> Optional[tuple[str, str]]:
        """The next open job as (id, text), for a caller that does the thinking itself
        (an agent with no LLM backend). `answer` takes the reply."""
        attempts, ideas = self.backlog()
        if attempts:
            return f"link:{attempts[0]}", f"{LINK_SYSTEM}\n\n{self._link_prompt(attempts[0])}"
        if ideas:
            return f"conclude:{ideas[0]}", f"{CONCLUDE_SYSTEM}\n\n{self._conclude_prompt(ideas[0])}"
        return None

    def answer(self, job: str, text: str) -> None:
        """Apply the reply to an open job. A reply that is not the asked JSON changes nothing."""
        kind, _, key = job.partition(":")
        attempts, ideas = self.backlog()
        if not (kind == "link" and key in attempts or kind == "conclude" and key in ideas):
            raise KeyError(f"no open job {job!r}")
        parsed = _parse(text)
        asked = (isinstance(parsed.get("links"), list) if kind == "link"
                 else bool(str(parsed.get("learning") or "").strip())) if isinstance(parsed, dict) else False
        if not asked:
            raise ValueError("the answer is not the JSON object the job asks for")
        with file_lock(self.root / "update.lock", timeout_s=60, stale_s=3600):
            (self._linked if kind == "link" else self._concluded)(key, LLMResult(text))

    # -- GraphLearnings -------------------------------------------------------

    def node(self, key: str) -> Optional[Node]:
        st = self._state()
        k = self._resolve(st, key)
        return self._node(st, k, self._scores()) if k else None

    def nodes(self, kind: Optional[str] = None) -> list[Node]:
        st = self._state()
        scores = self._scores()
        keys = []
        if kind in (None, "attempt"):
            keys += list(st.attempts)
        if kind in (None, "idea"):
            keys += list(st.all_ideas())
        if kind in (None, "note"):
            keys += list(st.notes)
        return [self._node(st, k, scores) for k in keys]

    def edges(self, key: Optional[str] = None, kind: Optional[str] = None) -> list[Edge]:
        st = self._state()
        k = self._resolve(st, key) if key is not None else None
        if key is not None and k is None:
            return []
        out = []
        if kind in (None, "link"):
            for l in st.links.values():
                if k is None or k in (l["attempt"], l["idea"]):
                    out.append(Edge("link", l["attempt"], l["idea"],
                                    {f: l.get(f) for f in ("key", "did", "result", "thought", "cites", "by")}))
        if kind in (None, "about"):
            for n in st.notes.values():
                if n.get("about") and (k is None or k in (n["key"], n["about"])):
                    out.append(Edge("about", n["key"], n["about"], {"by": n.get("by")}))
        return out

    def _node(self, st: _State, k: str, scores: dict) -> Node:
        if k in st.attempts:
            a = st.attempts[k]
            fields = {f: a.get(f) for f in ("seq", "name", "status", "producer", "parent")}
            fields["score"] = scores[k].score if k in scores else None
            return Node(k, "attempt", a.get("name", ""), fields, self)
        if k in st.notes:
            n = st.notes[k]
            return Node(k, "note", n["text"], {"about": n.get("about"), "by": n.get("by")}, self)
        idea = st.idea(k)
        learning = st.learnings.get(k) or {}
        return Node(k, "idea", idea.get("text", ""),
                    {"name": idea.get("name", ""), "anchor": bool(idea.get("anchor")),
                     "learning": learning.get("text", ""), "verdict": learning.get("verdict", ""),
                     "counts": learning.get("counts", {})}, self)

    # -- driver actions -------------------------------------------------------

    def anchor(self, name: str, text: str, by: str = "driver") -> str:
        st = self._state()
        key = "A-" + (re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32] or uuid.uuid4().hex[:6])
        if key in st.anchors:
            raise ValueError(f"anchor {key} exists; a driver changes it by editing {self.anchors_path}")
        self._anchor({"key": key, "name": name, "text": text, "by": by})
        return key

    def promote(self, key: str, by: str = "driver") -> str:
        st = self._state()
        idea = st.idea(key)
        if idea is None:
            raise KeyError(f"no idea {key!r}")
        if key in st.anchors:
            return key
        self._anchor({"key": key, "name": idea.get("name", ""), "text": idea.get("text", ""), "by": by,
                      "promoted": True})
        return key

    def _anchor(self, fields: dict) -> None:
        append_line(self.anchors_path, json.dumps({"op": "anchor", "at": now_iso(), **fields}))

    def rebuild(self, full: bool = False) -> None:
        """Tear down derived content. Full: links and ideas too, so Link runs again on
        every attempt. Otherwise only learnings, so Conclude runs again on every idea.
        The old file is kept beside the new one. Call `update` to derive again."""
        with file_lock(self.root / "update.lock", timeout_s=600, stale_s=3600):
            old = _read_jsonl(self.path)
            if self.path.exists():
                stamp, n = now_iso().replace(":", "")[:17], 0
                while (archive := self.path.with_name(f"derived-{stamp}{f'-{n}' if n else ''}.jsonl")).exists():
                    n += 1
                self.path.replace(archive)
            if full:
                for a in sorted(self.run.history, key=lambda a: a.seq):
                    self.add_attempt(a)
            else:
                for e in old:
                    if e.get("op") not in ("learning", "conclude_failed"):
                        append_line(self.path, json.dumps(e, default=repr))

    def backlog(self) -> tuple[list[str], list[str]]:
        """Attempts still to link and ideas still to conclude, oldest first."""
        st = self._state()
        attempts = sorted((k for k in st.attempts if k not in st.linked), key=lambda k: st.attempts[k]["seq"])
        ideas = [k for k in st.all_ideas() if st.stale(k)]
        return attempts, ideas

    def cost(self) -> float:
        return sum(float(e.get("cost_usd", 0.0)) for e in _read_jsonl(self.path))

    # -- Link -----------------------------------------------------------------

    def _tier(self, tier: str):
        return self.llm.get(tier) if hasattr(self.llm, "get") else self.llm

    def _link(self, attempt_id: str) -> float:
        reply = self._tier(self.config.link_tier).complete(self._link_prompt(attempt_id), LINK_SYSTEM)
        return self._linked(attempt_id, reply)

    def _link_prompt(self, attempt_id: str) -> str:
        ideas = self._state().all_ideas()
        known = "\n".join(f"- {k} | {i.get('name', '')}: {i.get('text', '')}" for k, i in ideas.items())
        return LINK_PROMPT.format(task=self.run.task.name,
                                  context=self.run.task.context.strip()[: self.config.context_chars],
                                  ideas=known or "(none yet)",
                                  attempt=self._digest(self.run.history.get(attempt_id)))

    def _linked(self, attempt_id: str, reply: LLMResult) -> float:
        a = self.run.history.get(attempt_id)
        ideas = self._state().all_ideas()
        parsed = _parse(reply.text) if not reply.error else None
        items = parsed.get("links") if isinstance(parsed, dict) else None
        open_ids = {m.id for m in self.run.store.for_attempt(a.id, include_sealed=False)}
        keys = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            idea = str(item.get("idea") or "")
            if idea not in ideas:
                name = str(item.get("name") or "").strip()
                if not name:
                    continue
                idea = "I-" + uuid.uuid4().hex[:6]
                self._write({"op": "idea", "key": idea, "name": name[:80],
                             "text": str(item.get("text") or "").strip(), "by": "link", "from": a.id})
                ideas[idea] = {"name": name}
            key = "K-" + uuid.uuid4().hex[:8]
            cites = [c for c in item.get("cites") or [] if c in open_ids]
            self._write({"op": "link", "key": key, "attempt": a.id, "idea": idea,
                         "did": str(item.get("did") or ""), "result": str(item.get("result") or ""),
                         "thought": str(item.get("thought") or ""), "cites": cites, "by": "link"})
            keys.append(key)
        error = reply.error or ("" if items is not None else "unparsed reply")
        self._write({"op": "linked", "attempt": a.id, "links": keys, "cost_usd": reply.cost_usd,
                     "error": error, "by": "link"})
        return reply.cost_usd

    def _digest(self, a: Attempt) -> str:
        """The attempt's own report: its record, measurements and log, cut to size."""
        run = self.run
        stage = run.working_stage
        scores = self._scores()
        parent = run.history.get(a.parent) if a.parent else None
        head = [f"attempt #{a.seq} | producer {a.producer} | parent {f'#{parent.seq}' if parent else '-'}"
                f" | status {a.status} | score at {stage}: {score_text(scores[a.id].score) if a.id in scores else '-'}"
                + (f" (parent {score_text(scores[parent.id].score)})" if parent and parent.id in scores else ""),
                f"name: {a.name}", "core direction: " + (a.core_direction or "(none)")]
        if a.meta.get("direction_change"):
            head.append(f"direction change declared: {a.meta['direction_change']}")
        if a.failure:
            head.append(f"failure: {a.failure[:600]}")
        for m in run.store.for_attempt(a.id, include_sealed=False):
            vals = ", ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.values().items())
            head.append(f"measurement {m.id} [{m.stage}] " + (vals if m.ok else "FAILED: " + m.errors[0][:200]))

        notes, evals, said = [], [], []
        for e in self._log(a):
            kind, p = e.get("kind"), e.get("payload") or {}
            if kind == "note":
                notes.append(f"- note: {p.get('text', '')}")
            elif kind == "draft_eval":
                parts = []
                for s in p.get("stages", []):
                    vals = ", ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}"
                                     for k, v in (s.get("readings") or {}).items())
                    parts.append(f"[{s.get('stage')}] " + (f"FAILED {str(s.get('errors'))[:160]}" if s.get("errors") else vals))
                evals.append("- eval: " + " ".join(parts))
            elif kind == "text" and p.get("text", "").strip():
                said.append(p["text"].strip()[:700])
            elif kind == "reflect_done" and p.get("text"):
                notes.append(f"- final name: {p['text'][:300]}")
            elif kind in ("error", "held"):
                notes.append(f"- {kind}: {str(p)[:300]}")

        budget = self.config.digest_chars
        out = "\n".join(head)
        notes_text = "\n".join(notes)[: budget // 3]
        evals_text = "\n".join(evals[-20:])[: budget // 6]
        room = max(0, budget - len(out) - len(notes_text) - len(evals_text))
        said_text = "\n".join(said)
        if len(said_text) > room:
            said_text = said_text[: room // 4] + "\n[...]\n" + said_text[-(room - room // 4):]
        for title, body in (("What the attempt recorded", notes_text), ("Draft evaluations", evals_text),
                            ("What the agent said while it worked", said_text)):
            if body:
                out += f"\n\n### {title}\n{body}"
        return out

    def _log(self, a: Attempt) -> list[dict]:
        try:
            raw = self.run.history.read(a.id, f"{RECORD_DIR}/log.jsonl").decode("utf-8")
        except (FileNotFoundError, KeyError):
            return []
        out = []
        for line in raw.splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    # -- Conclude -------------------------------------------------------------

    def _conclude(self, key: str) -> float:
        reply = self._tier(self.config.conclude_tier).complete(self._conclude_prompt(key), CONCLUDE_SYSTEM)
        return self._concluded(key, reply)

    def _links_to(self, st: _State, key: str) -> list[dict]:
        return sorted((l for l in st.links.values() if l["idea"] == key),
                      key=lambda l: st.attempts.get(l["attempt"], {}).get("seq", 0))

    def _conclude_prompt(self, key: str) -> str:
        st = self._state()
        idea = st.idea(key)
        links = self._links_to(st, key)
        scores = self._scores()
        counts = self._counts(st, links, scores)
        per = max(150, self.config.links_chars // max(1, len(links)))
        lines = []
        for l in links:
            a = st.attempts.get(l["attempt"], {})
            s = scores.get(l["attempt"])
            p = scores.get(a.get("parent"))
            delta = f" (vs parent {s.score - p.score:+.4g})" if s and p and _scalar(s.score, p.score) else ""
            line = (f"- #{a.get('seq')} [{a.get('status')}] score {score_text(s.score) if s else '-'}{delta} | "
                    f"did: {l['did']} | result: {l['result']}" + (f" | {l['thought']}" if l["thought"] else ""))
            lines.append(line[:per])
        best = self.run.views().best(self.run.working_stage)
        return CONCLUDE_PROMPT.format(
            task=self.run.task.name, stage=self.run.working_stage,
            run_best=f"{score_text(best[1].score)} (#{best[0].seq})" if best else "-",
            key=key, name=idea.get("name", ""), text=idea.get("text", ""),
            anchor="\nA driver set this idea as an anchor." if idea.get("anchor") else "",
            counts="\n".join(f"- {k}: {v}" for k, v in counts.items()), links="\n".join(lines))

    def _concluded(self, key: str, reply: LLMResult) -> float:
        st = self._state()
        links = self._links_to(st, key)
        read = sorted(l["key"] for l in links)
        counts = self._counts(st, links, self._scores())
        parsed = _parse(reply.text) if not reply.error else None
        text = str(parsed.get("learning") or "").strip() if isinstance(parsed, dict) else ""
        if not text:
            self._write({"op": "conclude_failed", "idea": key, "read": read, "cost_usd": reply.cost_usd,
                         "error": reply.error or "unparsed reply", "by": "conclude"})
            return reply.cost_usd
        verdict = str(parsed.get("verdict") or "open").lower()
        self._write({"op": "learning", "idea": key, "text": text,
                     "verdict": verdict if verdict in ("pays", "mixed", "fails", "open") else "open",
                     "read": read, "counts": counts, "cost_usd": reply.cost_usd, "by": "conclude"})
        return reply.cost_usd

    def _counts(self, st: _State, links: list[dict], scores: dict) -> dict:
        ids = list(dict.fromkeys(l["attempt"] for l in links))
        rows = [st.attempts.get(i, {}) for i in ids]
        scored = [(scores[i].score, st.attempts.get(i, {}).get("seq")) for i in ids if i in scores]
        deltas = [scores[i].score - scores[r["parent"]].score for i, r in zip(ids, rows, strict=True)
                  if i in scores and r.get("parent") in scores
                  and _scalar(scores[i].score, scores[r["parent"]].score)]
        counts: dict[str, Any] = {"links": len(links), "attempts": len(ids),
                                  "failed": sum(r.get("status") != "done" for r in rows),
                                  "scored": len(scored)}
        if scored:
            top = max(scored)
            counts["best"] = f"{score_text(top[0])} (#{top[1]})"
            if _scalar(*(s for s, _ in scored)):
                counts["median"] = score_text(statistics.median(s for s, _ in scored))
        if deltas:
            counts["vs parent"] = (f"{sum(d > 0 for d in deltas)} of {len(deltas)} better, "
                                   f"mean {statistics.mean(deltas):+.4g}")
        return counts

    # -- rendering ------------------------------------------------------------

    def _scores(self) -> dict:
        return self.run.views().scores(self.run.working_stage)

    def _map(self, st: _State) -> View:
        scores = self._scores()
        ideas = st.all_ideas()
        if not ideas and not st.notes:
            return View(EMPTY)
        uses = Counter(l["idea"] for l in st.links.values())
        anchors = [k for k in ideas if ideas[k].get("anchor")]
        rest = sorted((k for k in ideas if k not in anchors), key=lambda k: -uses[k])
        shown = rest[: self.config.map_ideas]
        out = [f"{len(ideas)} ideas from {len(st.linked)} attempts. Scores at stage {self.run.working_stage}, "
               f"higher is better. `learnings <idea>` shows one idea with its evidence; "
               f"`learnings search <words>` finds ideas."]
        if anchors:
            out += ["", "Anchors (set by the driver):"] + [self._idea_line(st, k, scores) for k in anchors]
        if shown:
            out += ["", "Ideas, most used first:"] + [self._idea_line(st, k, scores) for k in shown]
        if len(rest) > len(shown):
            out.append(f"... {len(rest) - len(shown)} more ideas (search them)")
        notes = list(st.notes.values())[-10:]
        if notes:
            out += ["", "Notes from strategies:"] + [self._note_line(n) for n in notes]
        return View("\n".join(out), anchors + shown + [n["key"] for n in notes])

    def _idea_line(self, st: _State, k: str, scores: dict) -> str:
        idea = st.idea(k)
        ids = {l["attempt"] for l in st.links.values() if l["idea"] == k}
        best = max((scores[i].score for i in ids if i in scores), default=None)
        learning = st.learnings.get(k)
        tail = (f"{learning['verdict']}: {_clip(learning['text'], 260)}" if learning
                else _clip(idea.get("text", ""), 160))
        return (f"- [{k}] {idea.get('name', '')} | {len(ids)} attempts"
                + (f", best {score_text(best)}" if best is not None else "") + f" | {tail}")

    def _note_line(self, n: dict) -> str:
        return f"- [{n['key']}] {_clip(n['text'], 260)}" + (f" (about {n['about']})" if n.get("about") else "")

    def _idea_view(self, st: _State, k: str) -> View:
        idea = st.idea(k)
        scores = self._scores()
        learning = st.learnings.get(k)
        out = [f"[{k}] {idea.get('name', '')}" + (" (anchor, set by the driver)" if idea.get("anchor") else ""),
               idea.get("text", "")]
        if learning:
            out += ["", f"Learning (version {st.versions[k]}, verdict {learning['verdict']}, "
                        f"from {len(learning.get('read', ()))} links):", learning["text"]]
            out += [f"  {c}: {v}" for c, v in (learning.get("counts") or {}).items()]
        links = sorted((l for l in st.links.values() if l["idea"] == k),
                       key=lambda l: st.attempts.get(l["attempt"], {}).get("seq", 0))
        if links:
            out += ["", f"Evidence ({len(links)} links):"]
            for l in links[-30:]:
                a = st.attempts.get(l["attempt"], {})
                s = scores.get(l["attempt"])
                out.append(f"- #{a.get('seq')} [{a.get('status')}] {score_text(s.score) if s else '-'} | "
                           f"{l['did']} -> {l['result']}" + (f" | {l['thought']}" if l["thought"] else ""))
        notes = [n for n in st.notes.values() if n.get("about") == k]
        if notes:
            out += ["", "Notes:"] + [self._note_line(n) for n in notes]
        return View("\n".join(out), [k])

    def _attempt_view(self, st: _State, k: str) -> View:
        a = st.attempts[k]
        links = [l for l in st.links.values() if l["attempt"] == k]
        if not links:
            state = "linked, no ideas found" if k in st.linked else "not linked yet"
            return View(f"#{a['seq']} {a.get('name', '')}: {state}", [k])
        out = [f"#{a['seq']} {a.get('name', '')}: ideas it used"]
        for l in links:
            idea = st.idea(l["idea"]) or {}
            out.append(f"- [{l['idea']}] {idea.get('name', '')}: {l['did']} -> {l['result']}"
                       + (f" | {l['thought']}" if l["thought"] else ""))
        return View("\n".join(out), [k] + [l["idea"] for l in links])


def _scalar(*scores: Any) -> bool:
    return all(isinstance(s, (int, float)) for s in scores)


def _clip(text: str, width: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= width else text[: width - 3] + "..."


def _parse(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        out = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return out if isinstance(out, dict) else None
