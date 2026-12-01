# Do the learnings without a backend

The learnings are an idea graph: each idea that the run tried, the attempts that tried it,
and a conclusion from their results. Agents read it before they choose what to try next.

With a backend, groundhog makes the graph itself: `groundhog learnings update`.
With no backend, a sub-agent does the thinking, and groundhog does the rest.

## The cycle

```
groundhog learnings job > job.txt          # the next open job; prints "no jobs" when all is done
# ... a sub-agent reads job.txt and writes answer.json ...
groundhog learnings answer JOB_ID answer.json
```

Repeat until there are no jobs. The first line of `job.txt` is `job <JOB_ID>`, for example
`job link:3f2a9c...` or `job conclude:I-80154c`. The id includes the word before the colon; copy it whole.
An answer that is not the JSON the job asks for is refused, and nothing changes.

Each new attempt gives one link job, then one conclude job for each idea it used
(also ideas that had a conclusion before). Expect 2 to 4 jobs for each attempt.

There are two kinds of job, and each job text explains its own answer format:

| Job | Question |
|---|---|
| **Link** | Which ideas did this attempt try, and what was the result for each? |
| **Conclude** | Given all attempts that tried this idea: does it pay, fail, or is it mixed? |

## Rules

- **Use a sub-agent that gets only the job text.** Then the answer comes from the evidence in the job, not from what you hope. You can run the commands and hand over `job.txt`, or one sub-agent can run the whole cycle itself until "no jobs"; then tell it to read nothing but the job texts.
- **A small, cheap model is sufficient.**
- **The answer is the JSON only.** Nothing is invented: each statement comes from the notes and readings in the job.
- **Reuse an idea that is in the list** when the attempt tried it. Make a new idea only for something that is not there.
- **Do it after each commit,** or after every few attempts. Do not let the backlog grow: the next attempt reads the graph.

## What the user or you can add

```
groundhog learnings anchor <name> "<text>"   # an idea the run must look at
groundhog learnings search <words>
groundhog learnings show <idea>
```
