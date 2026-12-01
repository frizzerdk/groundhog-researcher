# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`groundhog-researcher` runs coding agents in a loop on a user-defined task. A user defines a `Task` (data splits + context + a ladder of evaluation stages). Each agent session makes one attempt; every attempt, done or failed, is a commit in a git history under `.groundhog/` in the run dir. A learnings store derives an idea graph from the attempts' notes.

The package is published to PyPI as `groundhog-researcher` and exposes the `groundhog` / `ghg` CLI. It has no Python dependencies.

## Common commands

```bash
# Test suite (fast: about a minute)
uv run --extra dev pytest

# One area
uv run --extra dev pytest tests/test_run.py -x
uv run --extra dev pytest tests/test_cli_agents.py     # Copilot, Codex, Antigravity, OpenCode backends
uv run --extra dev pytest tests/test_claude_code.py    # Claude Code backend

# CLI (from source: uv run groundhog ...)
groundhog init my_task              # the starter task (MNIST with 50 labeled images)
groundhog guide [setup|iterate|learnings|loop|sync]   # how-to texts for a user's own agent
groundhog backends [--check]        # agent CLIs found; --check sends each a test prompt (costs calls)
groundhog loop N [--backend B] [--model M] [--parallel K] [--budget USD]
groundhog status | attempts | show REF [FILE] | best | trunks
groundhog eval TARGET [--through STAGE] [--final]
groundhog stage [STAGE]             # show or raise the working stage
groundhog learnings [list|show|search|anchor|promote|update|rebuild|job|answer]
groundhog remote [URL] | sync [--no-sealed]   # the record through a git remote
groundhog identity [git|default|"Name <mail>"]   # the author of the run's commits on this PC
groundhog attempt new|open|eval|note|direction-change|commit|close|resume|abort

# Live MNIST run (NOT a pytest test: costs money and time; run on request)
# Use when changes touch strategies/, agents/, loop.py or core/run.py.
cd examples/mnist && uv run --with numpy --with scikit-learn python task.py prepare
cd examples/mnist && GROUNDHOG_BACKEND=copilot uv run --with numpy --with scikit-learn python task.py loop 3 1 1 full runs/<new-dir>
```

New test runs start from an empty run dir; never resume an old one.

## Design principles (check new code against these)

- **base/ is interfaces only.** No implementation in base/. Changes to base/ need the owner's confirmation.
- **Strategies own the full attempt.** Select prior -> workspace -> agent work -> commit. Strategy logic never leaks into the loop; the loop only schedules.
- **Composed method pattern.** Strategy `__call__` reads like a story of named step methods.
- **Readings, never scores.** A stage returns readings; scoring is read-side through the stage's scorer. Never persist a score.
- **Toolkit is capabilities, not tools.** A plain container; consumers check what is there.
- **Config is self-documenting.** Every knob is `param(default, "description")`; `Config.describe()` lists them.
- **Nothing is discarded.** Every attempt is recorded; a session that stops early is held open, not dropped.
- **Trunks are derived, not stored.**

## Releasing

The version lives in ONE place: `src/groundhog/__init__.py` `__version__` (`pyproject.toml` is hatch-dynamic). The publish workflow rejects a tag that does not equal `__version__`.

Push a tag `v<version>` to trigger the trusted-publishing workflow (it reruns the test matrix first). Every release is a discrete decision: confirm with the user before commit, push or tag.

`checklist.md` lists what to check before a tag.

## Architecture

```
task.py -> Run (core/run.py) -> loop (loop.py) -> AgentAttempt (strategies/agent.py)
        -> AgentBackend (agents/*) -> Sandbox (sandboxes/local.py) -> the agent CLI
```

### `base/` - interfaces

- **`Task`**: `name`, `context`, `candidate` (file globs), `data` (`Split`s; `test=True` splits only measure), `stages` (the ladder), `seed_files`.
- **`Stage`**: `fn(candidate_dir, ctx) -> readings`, a `split`, a `scorer` (readings -> score, higher is better), `settings`, `timeout_s`. `StageFailed` stops the ladder.
- **`Strategy.__call__(toolkit, config=None)`** returns an `Attempt`, or a dict with `held` when the attempt stays open.
- **`AgentBackend.run(spec: AgentSpec) -> AgentResult`**. `AgentSpec` carries `goal`, `workspace`, `readable` dirs, `tools` (`AgentTool`s), `model`, `effort`, `budget_usd`, `timeout_s`, `session_id`, `resume`, `env`, `on_event`. Every backend must call `on_event` per normalized `AgentEvent`.
- **`LLM.complete(prompt, system) -> LLMResult`**: a single-turn completion.
- **`Sandbox.start(SandboxSpec) -> SandboxProcess`**; `enforced` says whether the sandbox itself holds the file boundary.

### `core/`

`run.py` (the `Run`, `Workspace`, working stage, gates at commit), `githistory.py` (attempts as git commits), `evaluate.py` + `evalworker.py` (the ladder, in a subprocess by default), `measurements.py`, `views.py` (ranking, families, trunks), `learnings.py` (`IdeaGraph`), `tools.py` (the agent tools: eval, note, attempts, show, learnings, direction-change), `sync.py` (the record through a git remote), `util.py` (process trees, memory caps).

`guides/*.md` are the texts `groundhog guide` prints; `templates/task.py` is the starter task `groundhog init` writes. Both ship in the wheel.

### `agents/`

- `claude_code.py`: `ClaudeCode` and `ClaudeLLM`. Session ids are set by the caller.
- `cli_agent.py`: `CliAgent`, the shared run for CLIs that print one JSON event per line, and `AgentLLM` (any agent backend as a single-turn LLM). A backend gives `command(spec, tool_dir)` and `events(raw, state)`.
- `copilot.py`, `codex.py`, `antigravity.py`, `opencode.py`: subclasses of `CliAgent`. These CLIs name their own sessions; `AgentResult.session_id` carries the id and the strategy stores it for resume.
- `mailbox.py`: tools reach the agent as `python gh.py <tool> [args]`; requests and answers are files in a shared folder, served by a thread on the host.
- `__init__.py`: the registry (`BACKENDS`, `make_agent`, `make_llm`, `installed`), `GROUNDHOG_BACKEND`, `GROUNDHOG_MODEL`.

Adding a backend: subclass `CliAgent`, add it to `BACKENDS`, add its event lines (copied from a real run) to `tests/test_cli_agents.py`.

## Sandbox contract

Agents write only in their workspace and may read the `readable` dirs. With `LocalSandbox` (`enforced = False`) each backend adds what its CLI offers: Claude gets restricted mode with deny rules on the read-only dirs; Codex gets its own `workspace-write` sandbox; Copilot, Antigravity and OpenCode run with their prompts off, so the rule is only stated in the prompt. No backend confines the shell. `docs/sandboxing.md` has the per-backend table.

## Repo-specific gotchas

**Cross-platform**: code must work on Linux and Windows. Use `pathlib.Path`; no OS-specific feature without a portable fallback.

**Windows console**: avoid non-ASCII separators like `·` or `→` in stdout. Use `|`, `:`, `-`.

**npm `.cmd` shims cut multi-line argv on Windows** at the first newline. Prompts go to the CLI on stdin or in a file, never as an argument.

**PowerShell tool calls**: Copilot and Codex use PowerShell on Windows, where a quoted program path needs `&` in front. `cli_agent.system_prompt` says so.

**Codex on Windows** runs commands as a sandbox user. A workspace made with `tempfile.mkdtemp` (owner-only ACL) is not writable for it; normal run-dir workspaces are.

**Copilot** rejects some model names its own config lists; `auto` works. It bills AI credits (token-based, $0.01 each): `session.usage_checkpoint.totalNanoAiu` is the session's total, 1e9 per credit. Premium requests exist only on legacy billing.

**Antigravity** (`agy`) replaced Gemini CLI for individual Google accounts; there is no Gemini CLI backend. It takes the prompt only as `-p=<prompt>` (no stdin), is not on PATH on Windows (`agents.find` looks in `%LOCALAPPDATA%/agy/bin`), and denies shell commands headless unless run with `--dangerously-skip-permissions`.

**Claude permission semantics**: `deny > allow`. A narrow allow is shadowed by a broader deny.

## Style for this repo

- Default to no comments. Add one only when the WHY is non-obvious.
- No backwards-compat shims, no `_` rename of "unused" vars, no `// removed` placeholders.
- Trust internal code; only validate at boundaries (user input, external APIs, subprocess output).
- Match scope: a bug fix shouldn't touch unrelated files.
