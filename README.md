# Groundhog Researcher

<p align="center">
  <img src="https://raw.githubusercontent.com/frizzerdk/groundhog-researcher/master/docs/mascot.png" width="300" alt="The Grindhog - Just One More Iteration">
</p>

*They called it Groundhog Day. But what was the groundhog doing? Running experiments. Keeping notes. Getting better, one iteration at a time.*

You define a task: the data, how a candidate is scored, and what the agent should know. Groundhog then runs coding agents in a loop. Each agent session makes one attempt, measures it, and writes down what it tried. Every attempt is kept, and the run learns from all of them.

## Install

```bash
uv tool install groundhog-researcher
```

This gives you the `groundhog` command (alias `ghg`). The package has no Python dependencies.

You also need one agent CLI, installed and signed in:

| Backend | CLI | Default model | Cost reported |
|---|---|---|---|
| `claude` | Claude Code (`claude`) | `haiku` | USD, from the CLI |
| `copilot` | GitHub Copilot CLI (`copilot`) | `auto` | AI credits used, at $0.01 per credit |
| `codex` | OpenAI Codex CLI (`codex`) | `gpt-6-luna` | none (tokens only) |
| `antigravity` | Google Antigravity CLI (`agy`) | `gemini-3.8-flash-low` | none (tokens only) |
| `opencode` | OpenCode (`opencode`, 1.18 or newer for the free models) | OpenCode's configured default | USD, when the provider gives it |

One backend is enough. It runs the agent sessions and also does the single-turn work that keeps the run's learnings.

## Quick start

```bash
groundhog init my_task          # writes my_task/task.py and a small data set
cd my_task
groundhog backends --check      # which agent CLIs answer on this machine
groundhog stage val             # rank attempts on the val stage
groundhog loop 5                # five agent attempts
groundhog status                # the ranking
```

The starter task is a small curve fit that needs only the standard library, so the loop works right away. Replace its data, context and stages with your problem.

To pick a backend or model:

```bash
groundhog loop 5 --backend copilot
groundhog loop 5 --backend codex --model gpt-6-luna
export GROUNDHOG_BACKEND=copilot      # the default when no --backend is given
export GROUNDHOG_MODEL=auto           # the default when no --model is given
```

With no choice made, groundhog uses the first backend it finds installed, in the order of the table above.

## A task

A task is one file, `task.py`, that defines a `Task` named `task`:

```python
from pathlib import Path
from groundhog import Task, Data, Split, Stage, Output, StageFailed

HERE = Path(__file__).resolve().parent

def evaluate(candidate: Path, ctx):
    """Score the files in `candidate` on the stage's split. Return readings, not a score."""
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

- A **stage** returns readings (a dict). Its **scorer** turns readings into a score, higher is better. Scores are computed when you look, never stored, so you can change a scorer later without running anything again.
- Raise `StageFailed("reason")` in a stage to stop the ladder for that candidate.
- A run starts on the first stage. `groundhog stage val` raises the **working stage**: the stage attempts are ranked on.
- Readings on a `test=True` split are sealed. They do not appear in the ranking or to the agents. Read them with `groundhog eval #3 --final --through test`.

See `examples/mnist/task.py` for a complete task with real data, time limits and a memory cap.

## What a run does

`groundhog loop N` makes N attempts. Each one is an agent session of one of three kinds:

- **refine**: build on a strong earlier attempt and keep its core idea.
- **fresh**: start from the seed files with a new core idea.
- **cross**: build on one attempt while reading another from a different line of ideas.

Inside its session the agent has a few tools: `eval` to measure its draft, `note` to record what it tried and saw, and tools to read the ranking, other attempts and the run's learnings. When the session ends, the attempt is committed with its files, its measurements and its log.

After each attempt a learner turns the notes into an idea graph: which ideas were tried, with what evidence. Later agents read it. `groundhog learnings` prints it.

A session that stops early (timeout, crash) is held open, not lost: `groundhog attempt open` lists held attempts, and `attempt resume`, `attempt close` or `attempt abort` settles them.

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

Every command reads `./task.py`; use `--task FILE` and `--run-dir DIR` for another task file or a separate run directory.

## From Python

The CLI calls the same pieces you can call yourself:

```python
from groundhog import Run, loop, AgentAttempt, make_agent, make_llm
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

`Tiers` maps the tier names `max`, `high`, `default`, `budget` and `cheap` to LLMs, so the learnings work can use a cheaper model than the agent. `AgentAttempt` takes `timeout_s`, `rounds`, `exposure` (`full` or `blind`) and more; `AgentAttempt.Config().describe()` lists them.

## Limits to know

- **Sandboxing.** By default the agent runs as a local process. Its file tools keep to the workspace, but its shell does not, on any backend: the rule "write only in your workspace" is then only stated in the prompt. Run untrusted tasks in a container or VM.
- **Spend limits.** `--budget` counts the cost a backend reports. It binds for Claude, Copilot (AI credits; a session's budget is also passed to the CLI as `--max-ai-credits`) and OpenCode, and does not bind for Codex and Antigravity, which report no cost; set a limit in the plan or the CLI there.
- **Platforms.** Linux and Windows are supported.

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
