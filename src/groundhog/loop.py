"""The simple loop: weighted strategy rotation, optional seed strategy, a few
workers in parallel, a spend limit. It only schedules; strategies do the work.
`between` strategies run after every attempt and decide themselves whether
there is work to do, so they never take an attempt slot. A learner thread beside
the workers updates the run's learnings store after every `learn_every` attempts,
so a slot never waits for it; at the end the store works off its backlog.
A strategy that holds its attempt open returns a dict with `held` and `cost_usd`.
Every process the loop starts gets a share of the cores for its maths threads.
"""

from __future__ import annotations

import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Optional, Sequence

from groundhog.base.history import Attempt
from groundhog.core.run import Run, pick_weighted
from groundhog.core.util import safe_print
from groundhog.core.views import score_text


def loop(run: Run, toolkit: Any, strategies: Sequence[tuple[Any, float]], n: int,
         seed_strategy: Any = None, parallel: int = 1, budget_usd: Optional[float] = None,
         between: Sequence[Any] = (), threads: Optional[int] = None, learn_every: int = 1,
         rng: Optional[random.Random] = None, out: Callable[[str], None] = safe_print) -> list[Attempt]:
    cap_threads(threads or max(1, (os.cpu_count() or 1) // max(1, parallel)))
    rng = rng or getattr(toolkit, "rng", None) or random.Random()
    if getattr(toolkit, "rng", None) is None:
        toolkit.rng = rng
    made: list[Attempt] = []
    side_cost: list[float] = []
    lock = threading.Lock()
    t0 = time.monotonic()

    def spent() -> float:
        return sum(a.cost_usd for a in made) + sum(side_cost)

    def call(i: int, strategy: Any) -> Any:
        started = time.monotonic()
        try:
            a = strategy(toolkit)
        except Exception as e:
            out(f"[{i}/{n}] {getattr(strategy, 'name', strategy)} crashed: {type(e).__name__}: {e}")
            return None
        if isinstance(a, Attempt):
            with lock:
                made.append(a)
            out(_line(run, i, n, a, time.monotonic() - started, spent()))
        elif isinstance(a, dict):
            with lock:
                side_cost.append(float(a.get("cost_usd", 0.0)))
            if "held" in a:
                out(f"[{i}/{n}] {getattr(strategy, 'name', strategy)} held open {a['held']}: "
                    f"{a.get('reason', '')[:80]} | ${a.get('cost_usd', 0.0):.3f} (total ${spent():.3f})")
            else:
                out(f"[{i}/{n}] {getattr(strategy, 'name', strategy)}: {a}")
        return a

    def one(i: int, strategy: Any) -> Optional[Attempt]:
        if budget_usd is not None and spent() >= budget_usd:
            return None
        a = call(i, strategy)
        if isinstance(a, Attempt):
            for s in between:
                call(i, s)
            with wake:
                pending.append(i)
                wake.notify()
        return a

    def learn(i: int) -> None:
        try:
            cost = run.learnings.update()
        except Exception as e:
            out(f"[{i}/{n}] learnings update crashed: {type(e).__name__}: {e}")
            return
        if cost:
            with lock:
                side_cost.append(cost)

    pending: list[int] = []
    wake = threading.Condition()
    stop = threading.Event()

    def learner() -> None:
        while True:
            with wake:
                wake.wait_for(lambda: stop.is_set() or len(pending) >= max(1, learn_every))
                if stop.is_set():
                    return
                i = pending[-1]
                pending.clear()
            learn(i)

    worker = threading.Thread(target=learner, name="learner", daemon=True)
    worker.start()
    try:
        leaders = [a for a in run.history if a.ok]
        if seed_strategy is not None and not leaders:
            one(0, seed_strategy)
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
            futures = []
            for i in range(1, n + 1):
                futures.append(pool.submit(one, i, pick_weighted(strategies, rng)))
                if parallel > 1 and i <= parallel:
                    time.sleep(0.5)
            for f in as_completed(futures):
                f.result()
    finally:
        with wake:
            stop.set()
            wake.notify()
        worker.join()
    backlog = getattr(run.learnings, "backlog", None)
    while backlog is not None and (budget_usd is None or spent() < budget_usd):
        before = backlog()
        if not any(before):
            break
        learn(n)
        if backlog() == before:
            break
    out(f"loop done: {len(made)} attempts, ${spent():.3f}, {time.monotonic() - t0:.0f}s")
    return made


def cap_threads(n: int) -> None:
    """numpy and scipy each reserve buffers for every BLAS thread at import: 1.5 GB per
    process on 32 cores, so thirty idle solver processes fill the Windows commit limit.
    A value already in the environment wins."""
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, str(n))


def _line(run: Run, i: int, n: int, a: Attempt, secs: float, spent: float) -> str:
    views = run.views()
    stage = run.working_stage
    scores = views.scores(stage)
    best = views.best(stage)
    mine = score_text(scores[a.id].score) if a.id in scores else "-"
    flags = f" [{','.join(a.flags)}]" if a.flags else ""
    status = a.status if a.ok else f"FAILED ({a.failure[:60]})"
    return (f"[{i}/{n}] {a.short} {a.producer} {status}{flags} | {stage}={mine} | "
            f"best={score_text(best[1].score) if best else '-'} | ${a.cost_usd:.3f} (total ${spent:.3f}) "
            f"| {secs:.0f}s | {a.name[:50]}")
