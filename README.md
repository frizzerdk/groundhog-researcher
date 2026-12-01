# Groundhog Researcher

<p align="center">
  <img src="https://raw.githubusercontent.com/frizzerdk/groundhog-researcher/master/docs/mascot.png" width="300" alt="The Grindhog - Just One More Iteration">
</p>

*They called it Groundhog Day. But what was the groundhog doing? Running experiments. Keeping notes. Getting better, one iteration at a time.*

Tell the groundhog how to measure your code, and let it iterate overnight. Wake up to a better solution, and to a full record of everything it tried on the way.

You bring a task: data, a function that measures a solution, and a few lines about the goal. Groundhog runs the coding agents you already have in a loop. Each session is one attempt: it writes code, measures it, and notes what it learned. The next one builds on the best work and those notes.

## Install

```bash
uv tool install groundhog-researcher --with numpy --with scikit-learn
```

This gives you the `groundhog` command (alias `ghg`). Groundhog itself has no Python dependencies; numpy and scikit-learn are for the starter task.

To let groundhog run agents alone (`groundhog loop`), you also need one agent CLI, installed and signed in:

| Backend | CLI | Default model | Cost reported |
|---|---|---|---|
| `claude` | Claude Code (`claude`) | `haiku` | USD |
| `copilot` | GitHub Copilot CLI (`copilot`) | `auto` | AI credits, at $0.01 each |
| `codex` | OpenAI Codex CLI (`codex`) | `gpt-6-luna` | none (tokens only) |
| `antigravity` | Google Antigravity CLI (`agy`) | the CLI's default (`agy models` lists them) | none (tokens only) |
| `opencode` | OpenCode (`opencode`) | OpenCode's own default | USD, when the provider gives it |

One backend carries the whole run: the agent sessions and the learnings.

## Quick start

There are two ways to use groundhog. Both write the same record, and you can mix them.

### With the agent you already use

Tell your coding agent:

> Run `groundhog guide setup` and set up a groundhog task for *my problem*.

The agent looks at your machine, asks you a few questions, writes `task.py` and checks it. Then it makes the attempts itself. Groundhog measures each attempt and keeps the record.

The guides are short texts for agents, and for you:

| Guide | What it covers |
|---|---|
| `groundhog guide setup` | Questions to the user, how to write a task, how to check it. |
| `groundhog guide iterate` | Making attempts by hand: new, measure, note, commit. |
| `groundhog guide learnings` | Building the idea graph with a sub-agent, when no backend is there. |
| `groundhog guide loop` | Starting the agent loop, reading it, scaling it. |
| `groundhog guide sync` | Sharing a run between PCs through a git remote. |

### With the agent loop

Groundhog starts the agent sessions itself and runs alone:

```bash
groundhog backends --check      # which agent CLIs answer on this machine?
groundhog init my_task          # the starter task
cd my_task
groundhog stage val             # rank attempts on the "val" stage
groundhog loop 5                # five agent attempts
groundhog status                # see how it went
```

### The starter task

How good can a digit classifier become with only 5 examples of each digit? The task gives the agent 50 labeled MNIST images. A solution is one file, `solution.py`, and its score is the accuracy on 2,000 images it did not see. The seed solution is a nearest-neighbour lookup.

A real run: the seed, then `groundhog loop 5` with Claude Haiku. It took 5 minutes and cost $0.08.

| Attempt | Kind | What it tried | Accuracy |
|---|---|---|---|
| 1 | seed | Nearest neighbour on raw pixels | 0.673 |
| 2 | refine | Blur, then cosine nearest neighbour on shifted copies | 0.740 |
| 3 | cross | Two blur passes, centred | 0.734 |
| 4 | refine | Double box blur | 0.742 |
| 5 | refine | Zero-padded blur, 9 shifted copies | 0.738 |
| 6 | fresh | Gradient-direction features and a linear classifier | 0.797 |

The refines of one idea reach a ceiling near 0.74. The fresh attempt starts a new line and passes it. `groundhog status` shows the ranking (shortened):

```
task mnist-50 | working stage val | 6 attempts
stage val: rank | attempt | score (spread, n) | name
  1 | #6 c6eea46 | 0.7965 (+-0, n=1) | HOG features + linear SVM (C=0.01): val 0.7965
  2 | #4 fcca02b | 0.742 (+-0, n=1)  | Double box blur + shifted cosine 1-NN: val 0.74
  3 | #2 ec509d6 | 0.7395 (+-0, n=1) | 3x3 blur before shifted cosine 1-NN: val 0.74
  ...
learnings: 7 ideas | backlog 0 attempts to link, 0 ideas to conclude
```

To use groundhog for your problem, replace the four marked parts of `task.py`: the context, the data, the stages and the seed.

### Pick a backend or a model

```bash
groundhog loop 5 --backend copilot
groundhog loop 5 --backend codex --model gpt-6-luna

export GROUNDHOG_BACKEND=copilot      # your default backend
export GROUNDHOG_MODEL=auto           # your default model
```

With no choice, groundhog uses the first backend it finds, in table order.

## Core concepts

| Concept | What it is |
|---|---|
| **Task** | Your problem: data, context, and a ladder of evaluation stages. |
| **Candidate** | The files that make up one solution. You say which files count. |
| **Stage** | One evaluation step. It returns readings (raw numbers), not a verdict. |
| **Scorer** | Turns a stage's readings into a score. You can change it later and run nothing again. |
| **Attempt** | One try: its files, its log and its notes. Never changed after it is recorded. |
| **Strategy** | What makes an attempt. The built-in one runs an agent to refine, start fresh, or cross two ideas. |
| **Learnings** | An idea graph the run builds from the attempts' notes: what was tried, and how it went. |
| **Toolkit** | What a strategy gets to work with: the run, an agent, an LLM. |

## Write a task

A task is one file, `task.py`, that defines a `Task` named `task`:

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

- **Stages return readings, scorers read them.** The scorer turns readings into one score; higher is better. Scores are never stored, so you can change a scorer and re-rank the whole history with no new runs.
- **The ladder goes from cheap to expensive.** A broken candidate then fails in seconds. Raise `StageFailed("reason")` to stop the ladder.
- **The working stage is where attempts are ranked.** A run starts on the first stage. `groundhog stage val` raises it. Agents cannot evaluate above it.
- **Test data stays out of the loop.** Readings on a `test=True` split are sealed from the ranking and the agents' tools. Read them with `groundhog eval 3 --final --through test`.

`examples/mnist/task.py` is the starter task for a GPU, with a memory cap and its own loop script.

## What happens in a run

```
my_task/
    task.py                 your task
    data/
    .groundhog/             everything the run records
        history.git         every attempt, as a git commit
        measurements/       readings per attempt and stage (test readings apart, sealed)
        learnings/          the idea graph
        inflight/           attempts that are open right now
```

`groundhog loop N` repeats these steps N times:

1. **Pick a strategy.** By default: refine three times in five, fresh once, cross once.
2. **Pick a prior.** An earlier attempt to build on; better-ranked ones are picked more often.
3. **Run one agent session.** The agent can `eval` its draft, read other attempts and the learnings, and `note` what it saw.
4. **Record the attempt.** Files, log and notes become one commit, measured on the working stage.
5. **Update the learnings.** The notes go into the idea graph that later agents read.

The three kinds of attempt:

| Kind | What the agent does |
|---|---|
| **refine** | Builds on a strong earlier attempt and keeps its core idea. |
| **fresh** | Starts from the seed files with a new core idea. |
| **cross** | Builds on one attempt while it reads another from a different line of ideas. |

Every attempt is kept, good or bad. A session that stops early (timeout, crash) is held open with its files: `groundhog attempt open` lists them, and `attempt resume`, `close` or `abort` settles one.

### Share a run between PCs

A run goes to git as two repos. The rest stays on the PC.

```
my_task/                    TASK REPO     yours: a normal git repo
    task.py
    data/                                 in the task repo when it is small
    .gitignore                            has the line .groundhog/
    .groundhog/
        history.git         RECORD REPO   every attempt; `groundhog sync` pushes and fetches it
        measurements/       RECORD REPO   test readings go on their own branch
        learnings/          RECORD REPO
        run.json            RECORD REPO
        work/  inflight/    THIS PC       open workspaces and sessions
        blobs/              THIS PC       attempt files above 5 MB
```

```bash
groundhog remote <url>          # once per PC: an empty private repo for the record
groundhog sync                  # fetch, merge, push; safe at any time
groundhog eval unranked         # measure, on this PC, the attempts that came from another PC
```

On a second PC: clone the task repo, then run the three commands. A reading counts in the ranking only when it was taken with the same data, evaluation code and library versions; `eval unranked` measures the rest again on this PC. Two PCs can each make an attempt 7; `groundhog show` then asks for the id. Details: `groundhog guide sync`.

### What the run learns

`groundhog learnings` prints the idea graph (the run above, shortened):

```
7 ideas from 6 attempts. Scores at stage val, higher is better.

- [I-38ae81] nearest-neighbour classifier | 5 attempts, best 0.742 | pays: ...
- [I-92dcbb] 3x3 box blur preprocessing | 4 attempts, best 0.742 | pays: ...
- [I-8dbe14] One-pixel shift augmentation | 3 attempts, best 0.742 | pays: ...
- [I-e205c2] PCA whitening with logistic regression | 1 attempts, best 0.7395 | fails: ...
- [I-92ad26] HOG gradient-orientation features | 1 attempts, best 0.7965 | open: ...
```

Each idea links to the attempts that tried it. To steer the run, add your own idea: `groundhog learnings anchor <name> "<text>"`.

## Commands

```
groundhog init [dir]                 write the starter task.py
groundhog guide [setup|iterate|learnings|loop|sync]
                                     a short how-to, for you or your agent
groundhog backends [--check]         the agent CLIs found; --check sends each a test prompt

groundhog loop N [--parallel K] [--budget USD] [--backend B] [--model M]
groundhog status                     ranking, open workspaces, learnings
groundhog attempts                   every attempt
groundhog show REF [FILE]            one attempt, or one of its files (REF is 3 or an id)
groundhog best | trunks              the leading attempt | the improvement chains
groundhog eval TARGET [--through STAGE] [--final]
                                     measure an attempt, a directory or a .py file;
                                     `eval unranked` measures what came from another PC
groundhog stage [STAGE]              show or raise the working stage
groundhog learnings [list|show|search|anchor|promote|update|rebuild|job|answer]

groundhog remote [URL]               show or set the git remote of the run's record
groundhog sync [--no-sealed]         fetch the record, merge, push
groundhog identity [git|default|"Name <mail>"]
                                     the author of the run's commits on this PC

groundhog attempt new|open|eval|note|direction-change|commit|close|resume|abort
                                     make an attempt by hand, or settle a held one
```

Every command reads `./task.py`. `--task FILE` and `--run-dir DIR` go before the command: `groundhog --run-dir runs/second status`.

## Use it from Python

### Several strategies in a weighted rotation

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
     strategies=[
         (AgentAttempt(mode="refine"), 14),     # mostly refine
         (AgentAttempt(mode="cross"), 5),       # sometimes combine two lines of ideas
         (AgentAttempt(mode="fresh"), 1),       # now and then, something new
     ],
     seed_strategy=AgentAttempt(mode="fresh"),  # the first attempt starts from the seed files
     n=20, parallel=2, budget_usd=5.0)
```

`AgentAttempt.Config().describe()` lists every knob (`timeout_s`, `rounds`, `effort`, `exposure`, ...).

### LLM tiers

The learnings do not need your best model. `Tiers` maps `max`, `high`, `default`, `budget` and `cheap` to LLMs; unnamed tiers use `default`.

```python
tiers = Tiers(
    default=make_llm("claude", "sonnet"),   # weighs the evidence for each idea
    cheap=make_llm("claude", "haiku"),      # links each attempt to the ideas it tried
)
```

### Your own strategy

A strategy is a class whose `__call__` makes an attempt. It needs no agent or LLM:

```python
from dataclasses import dataclass
from groundhog import Run, Strategy, Config, param
from task import task


@dataclass
class TweakConfig(Config):
    line: str = param("# tweaked\n", "The line to add to solution.py")


class Tweak(Strategy):
    Config = TweakConfig

    def __call__(self, toolkit, config=None):
        cfg = self.config.merged(config)
        run = toolkit.run
        best = run.views().best(run.working_stage)        # (attempt, score) or None
        ws = run.start(parent=best[0].id if best else None, producer=self.name)
        if not best:                                      # a fresh attempt names its idea
            (ws.path / "core_direction.md").write_text("Add comment lines.\n")
        solution = ws.path / "solution.py"
        solution.write_text(solution.read_text() + cfg.line)
        ws.evaluate()                                     # a draft measurement, logged
        ws.note("Added one line. No change expected.")
        return ws.commit(name="one more line")            # checks, measurement, record


run = Run(task, "runs/custom")
attempt = Tweak()(run.toolkit())
```

Give it to `loop` beside the built-in ones: `strategies=[(Tweak(), 1), (AgentAttempt(mode="refine"), 3)]`.

## Limits to know

- **Sandboxing.** The agent is a normal local process. Only Codex confines its shell; elsewhere "write only in your workspace" is a request in the prompt. **Run untrusted tasks in a container or a VM.** See [docs/sandboxing.md](docs/sandboxing.md).
- **Spend limits.** `--budget` stops the loop at the reported cost. Codex and Antigravity report none; set a limit in your plan there.
- **Platforms.** Linux and Windows.

## Architecture

```
base/         interfaces only: Task, Strategy, AgentBackend, LLM, Sandbox, history, learnings
core/         the run, git history, evaluation ladder, gates, views, learnings store
strategies/   AgentAttempt (refine | fresh | cross)
agents/       claude_code, copilot, codex, antigravity, opencode; the tool mailbox
llms/         tiers
sandboxes/    the local process
loop.py       the scheduling loop
cli.py        the groundhog command
```

`base/` defines the interfaces; everything else implements them.

## License

MIT
