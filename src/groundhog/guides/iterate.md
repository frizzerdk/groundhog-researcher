# Iterate by hand

You are an agent, and you improve a solution yourself. Groundhog is your record and your measurement.
The task is set up and checked (`groundhog guide setup`).

## The cycle

Each turn of the cycle is one attempt. One attempt tests one idea.

```
groundhog status                           # the ranking, open workspaces, learnings
groundhog learnings                        # the ideas tried so far, and how they went
groundhog show 3                           # one attempt: its notes and files

groundhog attempt new --parent 3           # prints a label and a workspace path
# ... change the candidate files in the workspace ...
groundhog attempt eval                     # measure the draft; not in the ranking
groundhog attempt note "What I changed, what I measured, what I think."
groundhog attempt commit --name "the change and its effect"   # numbers from `attempt eval`; a name cannot change later
```

After the commit the attempt is in the record and in the ranking. It cannot be changed.

## Which kind of attempt

| Kind | How | When |
|---|---|---|
| **Refine** | `attempt new --parent N`, with N a strong attempt. Keep its core idea. | Most of the time. |
| **Fresh** | `attempt new` with no parent. A new core idea, from the seed files. | The last refines gave no gain larger than the noise, or the learnings show an idea that nobody tried. |
| **Cross** | `attempt new --parent N`, and read an attempt from a different line of ideas with `show`. The record keeps one parent; name the other attempt in a note. | Two lines are both good for different reasons. |

## Rules

- **Work only in the workspace path.** Files that are not candidate files are kept with the attempt as extras.
- **`core_direction.md` names the core idea** of a line of attempts, in 1 to 5 lines. A fresh attempt must write it. An attempt with a parent keeps it. If you change the core idea, first run `groundhog attempt direction-change "why"`, then write the file again. Without these steps the attempt is recorded as failed.
- **Notes are facts with numbers.** One note for each idea you tried, also for the ideas that did not help. The learnings are made from the notes.
- **Record every attempt.** If the idea does not work: `groundhog attempt commit --failed "why" --name "the change"`. A bad result is a result. A failed attempt keeps no measurement, so write its numbers in a note first. Use `groundhog attempt abort` only for a workspace that was opened by mistake.
- **A failure close to a limit can be chance.** Run `attempt eval` again before you commit it as failed.
- **A difference smaller than the noise is not a gain.** An attempt with unchanged files gets the flag `no-change` and is not ranked.
- **Test data does not guide.** Do not read test readings while you iterate, and never choose between attempts by them. Use `groundhog eval N --final --through <test stage>` only when the user asks for a final number.
- **Do not change the measurement to get a better score.** If `task.py`, the data or the evaluation is wrong, stop and tell the user.
- **Do not edit `.groundhog/`.**

## More than one workspace

With several open workspaces, each command needs the label:
`attempt eval LABEL`, `attempt note "..." --label LABEL`, `attempt commit LABEL`.
Sub-agents can work in parallel, one workspace each.

## The working stage

Attempts are ranked on the working stage. When the best attempts differ by less than the noise there, raise it:

```
groundhog stage <next stage>
groundhog eval 7                           # measure the leading attempts on the new stage
```

## Learnings

`groundhog status` shows a backlog when attempts wait for the learnings.
With a backend: `groundhog learnings update`. Without: `groundhog guide learnings`.

## Tell the user

After every few attempts: the best score against the baseline, what was tried, what you try next.
At the end: `groundhog best`, and `groundhog show N <file>` prints a file of the winning attempt.
