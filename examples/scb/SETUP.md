# SCB harness task: setup

task.py uses `localscb.py`: a replay of SCB on this host, without Docker. It
runs on Linux and Windows. The Docker route (`gh_slop.py`, `configs/`) is kept
for later, when the agents run in containers.

## Local route (the default)

1. **Claude Code** on PATH, logged in with the subscription (`claude` works).
2. **uv** on PATH. The runner makes Python 3.12 venvs with it.
3. **Problems**: `git clone --depth 1 -c core.autocrlf=false https://github.com/SprocketLab/scb-problems .cache/scb-problems`,
   or set `SCBENCH_PROBLEMS_PATH`. Keep LF line endings: the tests hash the asset files.
4. **Host check**, once per host:

       python localscb.py reference --workers 6   # grade SCB's own solutions here
       python localscb.py hostskip                # write host_skip.json from that

   host_skip.json lists the problems this host cannot run (the reference
   passes < 90%) and the single tests the reference fails (dropped from totals).
5. **Run**: `python task.py freeze`, then `python task.py calibrate 3`.

The agent works in a temp dir with the harness as project config (`.claude/`),
in `claude -p --permission-mode dontAsk`: writes are allowed in its work dir only.
Reads and Bash are not sandboxed; the agents are trusted until Docker.

## Docker route (later)

SCB runs only on Linux, with Docker. On Windows use WSL2 or Docker Desktop.

### You install (admin rights, one time)

1. **Docker**: Docker Desktop with the WSL2 backend, or Docker Engine on Linux.
2. **SCB** in Linux: `git clone https://github.com/SprocketLab/slop-code-bench && cd slop-code-bench && uv sync`.
3. **Problems**: SCB downloads them to `~/.cache/scbench/problems` on first run,
   or set `SCBENCH_PROBLEMS_PATH` to a checkout of `scb-problems`.
4. **Auth**: `claude setup-token` (subscription), then `export CLAUDE_CODE_OAUTH_TOKEN=...`.
   SCB's provider `claude_code_oauth` reads it.
5. **Image**: `slop-code docker build-base configs/environments/docker-python3.12-uv.yaml`
   in the SCB checkout. SCB builds the agent layer (Claude Code 2.1.310, from
   `configs/agents/claude_code-gh.yaml`) on the first run.

### Run

    export GH_SCB_CMD="uv run --project /path/slop-code-bench python $(pwd)/gh_slop.py"
    export GH_SCB_WORKERS=3           # parallel containers
    python task.py freeze             # one baseline run on train: the frozen start
    python task.py calibrate 3        # three baseline runs on dev: the noise floor

## Cost (rough, subscription usage)

| Step | Agent runs | Checkpoints |
|------|-----------:|------------:|
| freeze | 12 | 24 |
| frozen stage | 12 | 12 |
| short stage | 12 | 36 |
| dev stage | 12 | 66 |
| calibrate 3 | 36 | 198 |

Run `task.py` (and the groundhog loop) in the same Linux environment as SCB:
the stages pass host paths (harness dir, problems view, run dirs) to `slop-code`.
