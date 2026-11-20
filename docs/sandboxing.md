# Sandboxing

An agent must write only in its workspace. It may read the directories the
strategy gives it. It must not see test readings. Today groundhog states these
rules to every agent, but only part of them is enforced.

## What holds the boundary

| Layer | What it does | Enforced? |
|---|---|---|
| The sandbox (`Sandbox`) | Starts the agent process. `LocalSandbox` is a plain local process. | No. `enforced = False`. |
| The agent CLI's own rules | Each backend adds what its CLI offers (table below). | Partly. Differs per backend. |
| The prompt | "Your workspace is X. Write files only there." | No. It is a request. |
| The referee (`Run`) | Caps the stage an agent can evaluate. Keeps test readings out of every tool answer. | Yes, for the tools. |

## Per backend, with `LocalSandbox`

| Backend | File tools | Shell |
|---|---|---|
| `claude` | Restricted mode. Writes only in the workspace. Edit and Write are denied on every read-only directory. User and project settings are ignored. | Not confined. |
| `codex` | Its own `workspace-write` sandbox: writes only in the workspace and the tool folder. | Confined by the same sandbox. Network is off. |
| `copilot` | All tools allowed, no prompts. | Not confined. |
| `antigravity` | All permissions skipped, no prompts. | Not confined. |
| `opencode` | All permissions skipped, no prompts. | Not confined. |

Only Codex confines the shell. On the other backends an agent can run any
command your user account can run.

## What this means

- **Trusted tasks on your own machine:** the defaults are enough. Agents follow the rule in practice.
- **Untrusted tasks, or data you must protect:** run the whole loop in a container or a VM.
- **Test readings:** they are stored in `.groundhog/measurements/sealed/`. No tool shows them, but an unconfined shell can read the files. For a strict hold-out, keep the test split off the machine and measure it later with `groundhog eval #N --final --through test`.
- **Blind agents** (`exposure="blind"`) get no leaderboard, no learnings and no run tools. They are told not to read the rest of the run. That is also only stated.
- **The learnings LLM** is the same agent CLI, run for one turn in an empty temporary directory, with no groundhog tools. Its own tools stay on.

## Limits that are enforced

- **Memory.** `LocalSandbox(memory_mb=...)` caps the agent process and its children. `SubprocessRunner(memory_mb=...)` caps each evaluation stage. Windows uses a job object, Linux uses `RLIMIT_DATA`.
- **Time.** `timeout_s` on the agent session and on each stage. At the limit the process tree is killed. The attempt is held open, not lost.
- **Stage cap.** An agent cannot evaluate above the working stage.
- **The record.** A workspace has no `.git`. Nothing inside it can change the attempt history.

## Writing an enforcing sandbox

Subclass `Sandbox`, set `enforced = True`, and implement `start(SandboxSpec)`.
The spec gives the command, the work directory, the readable directories, the
environment and the time limit. Tools reach the agent through files in a shared
folder, not a network port, so they work inside any sandbox that mounts that
folder. With `enforced = True` the Claude and Codex backends drop their own
rules and let the sandbox hold the boundary.

No enforcing sandbox ships with groundhog yet. A container sandbox is planned.
