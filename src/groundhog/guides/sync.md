# Share a run between PCs

A run has two parts that go to git, and they go to two different repos.

| Part | What | Which repo |
|---|---|---|
| **The task** | `task.py`, the evaluation code, small data | Your own repo. A normal git repo; you commit and push it. |
| **The record** | Every attempt, every measurement, the learnings | The record repo. Only `groundhog sync` writes to it. |

Everything else in `.groundhog/` stays on the PC: open workspaces, locks, and attempt files above 5 MB.

## Set it up

Make one empty, private repo for the record (GitHub, GitLab, or a bare repo on a server). Then, in the task folder:

```
groundhog remote <url of the record repo>
groundhog sync
```

The task repo's `.gitignore` must have the line `.groundhog/`. `groundhog init` writes it.

## On a second PC

```
git clone <url of the task repo>
cd <task folder>
groundhog remote <url of the record repo>
groundhog sync                  # fetches every attempt, measurement and learning
groundhog status
groundhog eval unranked         # measures, on this PC, the attempts that came from other PCs
```

Then work as usual, by hand or with `groundhog loop`. Run `groundhog sync` before you start and after you stop.

## What to know

- **`sync` is safe to run at any time, on any PC.** It fetches, merges and pushes. An attempt never changes, and each measurement is its own file, so two PCs cannot overwrite each other.
- **A reading counts only where it compares.** A reading taken with other data, other evaluation code or other library versions is kept, but it is not in the ranking of this PC. `groundhog status` says how many attempts this affects, and `groundhog eval unranked` measures them here.
- **Two attempts can have the same number.** Each PC counts its own attempts. When `groundhog show 7` names two attempts, the message lists their ids; use an id.
- **The data must be the same on each PC.** Keep small data in the task repo. For large data, fetch it the same way on each PC. Different data files give readings that do not compare.
- **Test readings are on their own branch** (`sealed`). `groundhog sync --no-sealed` leaves them at home.
- **The learnings are merged, not rebuilt.** If two PCs worked at the same time, two ideas can describe the same thing. `groundhog learnings rebuild --full` makes the graph again from all attempts (it costs LLM calls).
- **The commits are made as `groundhog <groundhog@localhost>`.** If the server refuses that address: `groundhog identity git` uses this PC's git name and mail, and `groundhog identity "Name <mail>"` sets one. It applies to new commits on this PC; the name is then in the record for everybody who can read the repo.
- **Do not use plain `git push` or `git pull` on the record repo.** The attempts are not branches, so plain git moves only a part of the record.
