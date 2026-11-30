# Release checklist

Tests do not catch these. Check each one before a tag.

## Code

- [ ] `uv run --extra dev pytest` passes on Linux and Windows.
- [ ] `uv run ruff check src tests` is clean.
- [ ] New code follows the design principles in `CLAUDE.md`. A change to `base/` has the owner's confirmation.
- [ ] `groundhog backends --check`: every installed backend answers.
- [ ] One live loop with a cheap model, from an empty run dir: `groundhog init t && cd t && groundhog stage val && groundhog loop 3`.
- [ ] If `strategies/`, `agents/`, `loop.py` or `core/run.py` changed: one MNIST loop (`examples/mnist`).
- [ ] If `core/sync.py` or `core/githistory.py` changed: `groundhog sync` between two PCs through a real remote, then `groundhog eval unranked` on the second one.
- [ ] If a guide changed: an agent that has only `groundhog guide` sets up a task and makes three attempts from an empty folder.

## Text that must match the code

- [ ] `README.md`: the backend table (CLI, default model, cost) matches `agents/*.py`.
- [ ] `README.md`: the command list matches `groundhog --help`.
- [ ] `README.md`: the task example uses names that `groundhog` exports.
- [ ] `docs/sandboxing.md`: the per-backend table matches each backend's `command()`.
- [ ] `CLAUDE.md`: commands, architecture and gotchas are current.
- [ ] `groundhog init` next steps name commands that exist.
- [ ] `src/groundhog/guides/*.md`: every command in a guide exists and takes those arguments.
- [ ] Each example's docstring matches its arguments.

## Version and release

- [ ] `__version__` in `src/groundhog/__init__.py` is the new version. It is the only place.
- [ ] `CHANGELOG.md` has an entry for it.
- [ ] The owner confirms each step separately: commit, push, merge to `master`, tag.
- [ ] Tag `v<version>`. The publish workflow reruns the tests and rejects a tag that differs from `__version__`.
- [ ] After publish: `uv tool install groundhog-researcher` in a clean environment, then `groundhog --version`.
