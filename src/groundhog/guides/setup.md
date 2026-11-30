# Set up a groundhog task

You are an agent, and you set up Groundhog Researcher for a user.
Groundhog keeps a record of every attempt at a task and measures each one the same way.
After the setup, you or an agent loop improve the solution, one attempt at a time.

Do the steps in order. Do not write files before step 2 is answered.

## 1. Look at the machine

```
groundhog --version            # not found: uv tool install groundhog-researcher
groundhog backends --check     # which agent CLIs answer (sends each a small test prompt)
```

A backend is an agent CLI that groundhog can start by itself. It is necessary only for
`groundhog loop` and for automatic learnings. With no backend, everything else works.

## 2. Ask the user

Ask all of these in one message. Give your recommendation with each question.

1. **Goal.** What must become better? Which number shows that it is better?
2. **Data.** Where is it? Which part may guide the work, and which part is kept back for the final test?
3. **Solution.** Which files make up a solution, and how is a solution called (a function, a script)?
4. **Limits.** Time and memory for one evaluation. Things that are not permitted (network, libraries, other data).
5. **Who makes the attempts?**
   - You, by hand: `groundhog guide iterate`. Needs no backend. Best for the start.
   - An agent loop: `groundhog guide loop`. Needs a backend from step 1. Runs alone, for hours if necessary.
6. **Who does the learnings?** (The run's summary of which ideas were tried and how they went.)
   - A backend from step 1. Say which one and that it costs a small amount for each attempt.
   - A sub-agent of yours: `groundhog guide learnings`. Needs no backend.
7. **Is the run shared?** If other people or other PCs work on it: `groundhog guide sync`. It needs one empty git repo for the record.

## 3. Write the task

`groundhog init <dir>` writes a `task.py` that works, with a small example problem.
Change that file; keep its structure. Follow these rules:

1. **One score, higher is better.** A stage returns readings (raw numbers). Its scorer makes the score from them.
2. **Cheap stage first.** The first stage must fail a broken solution in seconds.
3. **Keep a test split.** Mark it `test=True`. It measures; it never guides.
4. **Context says what, not how.** The goal, the interface a solution must have, the rules, what counts as better.
5. **The seed files run and score badly.** The first attempt must have something to measure.
6. **Limits are in the evaluation, not in the text.** Timeouts, memory caps, checks on the output. An agent improves what you measure, and nothing else.
7. **Few candidate files.** Only the files that make up a solution.
8. **The evaluation is repeatable.** Fixed random seeds where you can.

## 4. Check the task before the first real attempt

Record the unchanged seed files as attempt 1. This is the baseline.

```
groundhog stage <last stage that is not a test stage>
groundhog attempt new                      # prints the workspace path
# write core_direction.md in the workspace: the idea of the seed, for example "Nearest neighbour on raw pixels."
groundhog attempt eval                     # run it twice
groundhog attempt eval
groundhog attempt commit --name "baseline"
groundhog eval 1 --final --through <test stage>
```

Then make sure of each point:

- **Every stage runs**, and you know how long each one takes.
- **Noise.** The two evaluations of the same files differ by less than the gain you hope to find. If not: more data in the stage, or fixed seeds.
- **Direction.** A solution that you know is better scores higher. Try one in a scratch directory: `groundhog eval <dir>`.
- **Failure.** A broken solution fails at the first stage, with a reason that a reader can act on.

If the checks show a fault, correct `task.py` now. A change to the evaluation after the run has started makes old and new attempts hard to compare.

## 5. Report and continue

Tell the user: the baseline score, the noise, the time for one evaluation, and the answers to questions 5 and 6.
Then continue with `groundhog guide iterate` or `groundhog guide loop`.
