# Run the agent loop

`groundhog loop N` makes N attempts alone. For each attempt it starts one session of a backend
(an agent CLI), in its own workspace. Then it records the attempt and updates the learnings.

Before you start: a backend answers (`groundhog backends --check`), and the task is checked (`groundhog guide setup`).

## 1. Start small

```
groundhog loop 3 --backend <name> --budget 2
groundhog status
groundhog attempts
groundhog show 2
```

Read each attempt before you scale up:

- Did the agent do real work, or did it stop early?
- Do the scores differ, and by more than the noise?
- Did an attempt fail? Read why. A fault in the task shows here first.
- What did one attempt cost, in money and in time?

## 2. Scale up

| Knob | Use it when |
|---|---|
| A larger N | The small run looks correct. |
| `--parallel K` | K evaluations at the same time do not fight for CPU, GPU or memory. |
| `--model M` | The attempts are shallow, or they repeat each other. |
| `--budget USD` | Always. It caps each session and stops the loop at the total. Codex and Antigravity report no cost, so set a limit in your plan there. |

A long loop belongs in a terminal of its own. `groundhog status` works from a second shell while it runs.

## 3. While it runs, and after

- **Held attempts.** A session that stops early (timeout, crash) is kept open with its files.
  `groundhog attempt open` lists them. Then `attempt resume LABEL`, `attempt close LABEL` or `attempt abort LABEL`.
- **Steer.** `groundhog learnings anchor <name> "<text>"` adds an idea that later attempts read.
- **Raise the stage** when the leading attempts differ by less than the noise: `groundhog stage <next stage>`.
- **Mix.** You can make attempts by hand between loops (`groundhog guide iterate`). They share one record.

## 4. Take the result

```
groundhog best
groundhog eval N --final --through <test stage>    # the test reading, kept out of the ranking
groundhog show N <file>                            # prints a file of that attempt
```

## Safety

The agent is a normal local process. Only Codex confines its shell; for the others, "write only in your workspace" is a request.
Run a task that you do not trust in a container or a VM.
