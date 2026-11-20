# Groundhog Researcher

<p align="center">
  <img src="https://raw.githubusercontent.com/frizzerdk/groundhog-researcher/master/docs/mascot.png" width="300" alt="The Grindhog - Just One More Iteration">
</p>

*They called it Groundhog Day. But what was the groundhog doing? Running experiments. Keeping notes. Getting better, one iteration at a time.*

You define a task. Groundhog runs coding agents on it in a loop. Each agent session makes one attempt, measures it, and reports what it tried. Every attempt is kept, and the run learns from all of them.

```
 task.py                 the loop                          the record (.groundhog/)
+-----------+     +----------------------+     +-------------------------------------+
| data      |     | pick a strategy:     |     | attempts      a git history         |
| context   | --> |  refine/fresh/cross  | --> | measurements  readings, per stage   |
| stages    |     | one agent session    |     | learnings     an idea graph         |
+-----------+     | = one attempt        |     +-------------------------------------+
                  +----------------------+                      |
                             ^                                  |
                             +--- ranking + learnings ----------+
```

## Install

```bash
uv tool install groundhog-researcher
```

You get the `groundhog` command (alias `ghg`). The package has no Python dependencies.

You also need **one agent CLI**, installed and signed in:

| Backend | CLI | Default model | Cost reported |
|---|---|---|---|
| `claude` | Claude Code (`claude`) | `haiku` | USD |
| `copilot` | GitHub Copilot CLI (`copilot`) | `auto` | AI credits, at $0.01 each |
| `codex` | OpenAI Codex CLI (`codex`) | `gpt-6-luna` | none (tokens only) |
| `antigravity` | Google Antigravity CLI (`agy`) | `gemini-3.8-flash-low` | none (tokens only) |
| `opencode` | OpenCode (`opencode`) | OpenCode's own default | USD, when the provider gives it |

One backend does the whole run: the agent sessions and the learnings.

## Quick start

```bash
groundhog init my_task          # writes my_task/task.py and a small data set
cd my_task
groundhog backends --check      # which agent CLIs answer on this machine
groundhog stage val             # rank attempts on the val stage
groundhog loop 5                # five agent attempts
groundhog status                # the ranking
```

The starter task is a small curve fit. It needs only the standard library, so the loop works at once. Replace its data, context and stages with your problem.

**Choose a backend or a model:**

```bash
groundhog loop 5 --backend copilot
groundhog loop 5 --backend codex --model gpt-6-luna
export GROUNDHOG_BACKEND=copilot      # used when no --backend is given
export GROUNDHOG_MODEL=auto           # used when no --model is given
```

With no choice, groundhog uses the first backend it finds, in the order of the table.

## A task

A task is one file, `task.py`, with a `Task` named `task`:

```python
from pathlib import Path
from groundhog import Task, Data, Split, Stage, StageFailed

HERE = Path(__file__).resolve().parent

def evaluate(candidate: Path, ctx):
    """Measure the files in `candidate` on the stage's split. Return readings, not a score."""
    rows = load(ctx.split_paths()[0])
    return {"accuracy": run_solution(candidate / "solution.py", rows)}

task = Task(
    name="my-task",
    context="What the agent must write, the rules, and what counts as better.",
    candidate=["solution.py"],                      # the files that make up a candidate
    data=Data(splits=[
        Split("val", [HERE / "data" / "val.csv"]),
        Split("test", [HERE / "data" / "test.csv"], test=True),   # measures only, never steers
    ], root=HERE / "data"),
    stages=[                                        # the ladder: cheap first
        Stage("smoke", evaluate, split="val", timeout_s=30,
              scorer=lambda r: 0.0 if "accuracy" in r else None),
        Stage("val", evaluate, split="val", timeout_s=120,
              scorer=lambda r: r.get("accuracy")),
        Stage("test", evaluate, split="test", timeout_s=600,
              scorer=lambda r: r.get("accuracy")),
    ],
    seed_files={"solution.py": "def predict(x):\n    return 0\n"},
    source=Path(__file__),
)
```

- **Readings, then scores.** A stage returns readings (a dict). Its scorer turns readings into a score; higher is better. Scores are computed when you look and are never stored. You can change a scorer later and run nothing again.
- **The ladder.** Stages run in order, cheap first. Raise `StageFailed("reason")` to stop the ladder for a candidate.
- **The working stage** is the stage attempts are ranked on. A run starts on the first stage. `groundhog stage val` raises it.
- **Test readings are sealed.** A `test=True` split does not appear in the ranking or to the agents. Read it with `groundhog eval #3 --final --through test`.

`examples/mnist/task.py` is a complete task with real data, time limits and a memory cap.

## What a run does

`groundhog loop N` makes N attempts. Each attempt is one agent session of one kind:

| Kind | What the agent does |
|---|---|
| **refine** | Builds on a strong earlier attempt. Keeps its core idea. |
| **fresh** | Starts from the seed files with a new core idea. |
| **cross** | Builds on one attempt while it reads another from a different line of ideas. |

- **In the session** the agent has tools: `eval` measures its draft, `note` reports what it tried and saw, and `attempts`, `show` and `learnings` read the run.
- **At the end** the attempt is committed with its files, its measurements and its log.
- **After each attempt** a learner turns the notes into an idea graph: which ideas were tried, and with what evidence. Later agents read it. `groundhog learnings` prints it.
- **A session that stops early** (timeout, crash) is held open, not lost. `groundhog attempt open` lists held attempts. `attempt resume`, `attempt close` or `attempt abort` settles one.

Everything is stored under `.groundhog/` in the run directory. The attempt history is a git repository (`.groundhog/history.git`).

## Commands

```
groundhog init [dir]                 write a starter task.py and data
groundhog backends [--check]         the agent CLIs found; --check sends each a test prompt

groundhog loop N [--parallel K] [--budget USD] [--backend B] [--model M]
groundhog status                     ranking, open workspaces, learnings
groundhog attempts                   every attempt
groundhog show REF [FILE]            one attempt, or one of its files (REF is #3 or an id)
groundhog best | trunks              the leading attempt | the improvement chains
groundhog eval TARGET [--through STAGE] [--final]
                                     measure an attempt, a directory or a .py file
groundhog stage [STAGE]              show or raise the working stage
groundhog learnings [list|show|search|anchor|promote|update|rebuild]

groundhog attempt new|open|eval|note|direction-change|commit|close|resume|abort
                                     make an attempt by hand, or settle a held one
```

Every command reads `./task.py`. Use `--task FILE` for another task file and `--run-dir DIR` for a separate run directory.

## From Python

The CLI calls the same parts that you can call:

```python
from groundhog import Run, AgentAttempt, make_agent, make_llm
from groundhog.loop import loop
from groundhog.core.learnings import IdeaGraph
from groundhog.llms.tiers import Tiers
from task import task

run = Run(task, "runs/first", working_stage="val")
tiers = Tiers(default=make_llm("copilot"))
run.learnings = IdeaGraph(run, llm=tiers)
toolkit = run.toolkit(agent=make_agent("copilot"), llm=tiers)

loop(run, toolkit,
     strategies=[(AgentAttempt(mode="refine"), 3), (AgentAttempt(mode="fresh"), 1),
                 (AgentAttempt(mode="cross"), 1)],
     n=20, seed_strategy=AgentAttempt(mode="fresh"), parallel=2, budget_usd=5.0)
```

- **`Tiers`** maps the tier names `max`, `high`, `default`, `budget` and `cheap` to LLMs. The learnings can then use a cheaper model than the agent.
- **`AgentAttempt`** takes `timeout_s`, `rounds`, `exposure` (`full` or `blind`) and more. `AgentAttempt.Config().describe()` lists every knob.

## Limits to know

- **Sandboxing.** The agent runs as a local process. Only Codex confines the agent's shell. On the other backends the rule "write only in your workspace" is a request in the prompt. **Run untrusted tasks in a container or a VM.** See [docs/sandboxing.md](docs/sandboxing.md).
- **Spend limits.** `--budget` stops the loop when the reported cost reaches it. It works for Claude, Copilot and OpenCode. Codex and Antigravity report no cost, so set a limit in your plan there.
- **Platforms.** Linux and Windows.

## Layout

```
base/         interfaces: Task, Strategy, AgentBackend, LLM, Sandbox, history, learnings
core/         the run, git history, evaluation ladder, gates, views, learnings store
strategies/   AgentAttempt (refine | fresh | cross)
agents/       claude_code, copilot, codex, antigravity, opencode; the tool mailbox
llms/         tiers
sandboxes/    the local process
loop.py       the scheduling loop
cli.py        the groundhog command
```

## License

MIT
