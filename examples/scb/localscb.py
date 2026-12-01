"""SlopCodeBench without Docker: the agent runs on this host, the hidden tests too.

This follows SCB's own runner (agent_runner/runner.py, evaluation/pytest_runner.py)
step by step, with three changes:
- No container. Each problem gets a work dir; the harness goes in as project
  config (`.claude/`), and only project settings load, so the user's own
  ~/.claude (memory, skills, agents) never reaches the agent.
- Claude's permission rules, not a container, hold the boundary: file tools
  write only inside the work dir and never into `.claude/`. Bash is not
  confined: the agent is trusted for now.
- No early stop: every checkpoint runs, whatever the one before scored.

Per checkpoint: a new Claude session (SCB resets the context per checkpoint)
gets SCB's `just-solve` prompt; the work dir is snapshotted; the snapshot is
graded in a fresh venv built from its requirements.txt, with the checkpoint's
tests (and the earlier ones, when the problem says include_prior_tests).

    python localscb.py reference file_backup cfgpipe   # grade the reference solutions
    python localscb.py run file_backup --upto 1        # one agent run
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from groundhog.core.util import run_killable

HERE = Path(__file__).resolve().parent
PROBLEMS = Path(os.environ.get("SCBENCH_PROBLEMS_PATH") or HERE / ".cache" / "scb-problems")
CACHE = HERE / ".cache"
# Venvs and grade dirs churn many files: keep them out of the repo tree (editors index it).
SCRATCH = Path(os.environ.get("GH_SCB_SCRATCH") or Path(tempfile.gettempdir()) / "ghscb")
ENV_LOCK = threading.Lock()
# Built by `localscb.py hostskip` from the reference grading: what this host cannot run.
HOST_FILE = HERE / "host_skip.json"
HOST = json.loads(HOST_FILE.read_text(encoding="utf-8")) if HOST_FILE.exists() else {"problems": {}, "tests": {}}
MODEL = os.environ.get("GH_SCB_MODEL", "haiku")
# SCB runs in a Linux container: UTF-8 is the default file encoding there. On
# Windows, Python falls back to cp1252 and reference solutions crash on UTF-8 data.
LINUXLIKE = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
MAX_TURNS = 100
AGENT_TIMEOUT_S = 45 * 60
TEST_DEPS = ["pytest", "pytest-json-report", "pytest-timeout", "jsonschema", "deepdiff"]
SKIP = {".claude", ".venv", "venv", "env", "__pycache__", ".evaluation_tests", ".pytest_cache", ".git",
        ".mypy_cache", ".ruff_cache", "node_modules"}

PROMPT = """\
Implement a program that 100% solves the specification. That is all you need to do.
{venv}
Your task is:
{spec}"""
FIRST = ("Use a virtual environment and ensure that a `requirements.txt` is present with any "
         "dependencies you need to solve the problem.\n")
LATER = ("Keep using the same virtual environment you started with, update `requirements.txt` "
         "with any new dependencies you need.\n")
CANARY = re.compile(r"^<!-- [\s\S]+? -->\n?")


def config(name: str) -> dict:
    return yaml.safe_load((PROBLEMS / name / "config.yaml").read_text(encoding="utf-8"))


def checkpoints(cfg: dict) -> list[str]:
    return sorted(cfg["checkpoints"], key=lambda k: cfg["checkpoints"][k]["order"])


def prompt(name: str, cfg: dict, cp: str, first: bool) -> str:
    spec = CANARY.sub("", (PROBLEMS / name / f"{cp}.md").read_text(encoding="utf-8"))
    entry = f"{cfg['entry_file']}.py"
    spec = spec.replace("%%%ENTRYPOINT:entry_command%%%", f"python {entry}")
    spec = spec.replace("%%%ENTRYPOINT:entry_file%%%", entry)
    return PROMPT.format(venv=FIRST if first else LATER, spec=spec.strip())


def posix(p: Path) -> str:
    return Path(p).resolve().as_posix()


# -- the agent -------------------------------------------------------------------

def install_harness(harness: Path | None, ws: Path) -> None:
    dest = ws / ".claude"
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    if harness is not None:
        shutil.copytree(harness, dest, dirs_exist_ok=True)


def claude_cmd() -> list[str]:
    exe = shutil.which("claude") or "claude"
    allow = ["Bash", "Read", "Glob", "Grep", "Edit(./**)", "Write(./**)", "NotebookEdit(./**)",
             "Skill", "Task", "Agent", "TodoWrite"]
    # Kill by name reaches every process on the host: Haiku ran `taskkill //F //IM python.exe`
    # to restart its server and killed the runner itself. Kill by PID stays allowed.
    deny = [f"{t}(./.claude/**)" for t in ("Edit", "Write")] + [
        "Bash(taskkill *IM *)", "Bash(taskkill *im *)", "Bash(pkill *)", "Bash(killall *)",
        "Bash(*Stop-Process*-Name*)"]
    return [exe, "-p", "--output-format", "stream-json", "--verbose", "--model", MODEL,
            "--max-turns", str(MAX_TURNS), "--setting-sources", "project,local", "--strict-mcp-config",
            "--permission-mode", "dontAsk", "--allowedTools", ",".join(allow),
            "--disallowedTools", ",".join(deny)]


def run_agent(ws: Path, text: str, out: Path) -> dict:
    (out / "prompt.txt").write_text(text, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("CLAUDE_CODE_") and k != "CLAUDECODE"}
    env.update(LINUXLIKE)
    t0 = time.monotonic()
    try:
        p = run_killable(claude_cmd(), AGENT_TIMEOUT_S, input=text.encode("utf-8"), cwd=ws, env=env)
        raw, err, timed_out = p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace"), False
    except subprocess.TimeoutExpired as e:
        raw = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else ""
        err, timed_out = "", True
    (out / "agent.jsonl").write_text(raw, encoding="utf-8")
    final = {}
    for line in raw.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            final = ev
    return {"cost": float(final.get("total_cost_usd") or 0.0), "steps": int(final.get("num_turns") or 0),
            "agent_status": "timeout" if timed_out else (final.get("subtype") or f"no result: {err[-300:]}"),
            "agent_seconds": round(time.monotonic() - t0, 1)}


def snapshot(ws: Path, dest: Path, top_skip: frozenset = frozenset()) -> None:
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(ws, dest, ignore=lambda d, names: [
        n for n in names if n in SKIP or (Path(d) == ws and n in top_skip)])


def asset_tops(cfg: dict) -> frozenset:
    return frozenset(Path(spec.get("save_path") or spec["path"]).parts[0]
                      for spec in (cfg.get("static_assets") or {}).values())


def materialize(name: str, cfg: dict, ws: Path) -> None:
    """SCB copies each static asset into the agent's work dir, at its save_path
    (default: its path). The agent's code reads them there."""
    for spec in (cfg.get("static_assets") or {}).values():
        src = PROBLEMS / name / spec["path"]
        dst = ws / (spec.get("save_path") or spec["path"])
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)


# -- grading ---------------------------------------------------------------------

def uv(*args: str, timeout: float = 900) -> subprocess.CompletedProcess:
    return subprocess.run(["uv", *args], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def venv_python(v: Path) -> Path:
    return v / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def test_env(deps: list[str]) -> Path:
    """A venv holding pytest and the problem's test deps, shared by every run."""
    key = hashlib.sha256(" ".join(sorted(deps)).encode()).hexdigest()[:12]
    v = SCRATCH / "testenvs" / key
    with ENV_LOCK:
        if venv_python(v).exists():
            return v
        tmp = v.with_name(v.name + f".tmp{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        for args in (("venv", "-q", "--python", "3.12", str(tmp)),
                     ("pip", "install", "-q", "--python", str(venv_python(tmp)), *deps)):
            p = uv(*args)
            if p.returncode:
                raise RuntimeError(f"test env (exit {p.returncode}): {p.stderr[-800:]}")
        tmp.rename(v)
    return v


def program_env(snap: Path, grade: Path) -> tuple[Path, str]:
    v = grade / ".venv-eval"
    p = uv("venv", "-q", "--python", "3.12", str(v))
    if p.returncode:
        return v, f"venv (exit {p.returncode}): {p.stderr[-500:]}"
    # Linux has the IANA zone database in the OS; Windows needs it from PyPI for zoneinfo.
    p = uv("pip", "install", "-q", "--python", str(venv_python(v)), "tzdata")
    if p.returncode:
        return v, f"tzdata (exit {p.returncode}): {p.stderr[-500:]}"
    req = snap / "requirements.txt"
    if req.exists() and req.read_text(encoding="utf-8", errors="replace").strip():
        p = uv("pip", "install", "-q", "--python", str(venv_python(v)), "-r", str(req))
        if p.returncode:
            return v, f"requirements (exit {p.returncode}): {p.stderr[-500:]}"
    return v, ""


def copy_tests(name: str, cfg: dict, cp: str, dest: Path) -> list[str]:
    """Copy every test file (a later checkpoint's tests can import an earlier one's
    helpers) and return the test files this checkpoint runs."""
    order = checkpoints(cfg)
    prior = cfg["checkpoints"][cp].get("include_prior_tests")
    keep = [f"test_{c}.py" for c in (order[:order.index(cp) + 1] if prior else [cp])]
    src = PROBLEMS / name / "tests"
    dest.mkdir(parents=True)
    for item in src.iterdir():
        if item.is_dir():
            if item.name != "__pycache__":
                shutil.copytree(item, dest / item.name)
        else:
            shutil.copy2(item, dest / item.name)
    return [f"{dest.name}/{k}" for k in keep if (dest / k).exists()]


def assets(name: str, cfg: dict, tests: Path) -> dict[str, str]:
    env = {}
    for a, spec in (cfg.get("static_assets") or {}).items():
        dest = tests / "assets" / a
        if not dest.exists():
            shutil.copytree(PROBLEMS / name / spec["path"], dest)
        env[f"SCBENCH_ASSET_{a.upper()}"] = str(dest)
    if env:
        env["SCBENCH_ASSETS_DIR"] = str(tests / "assets")
    return env


def group(test: dict, cp: str, cfg: dict) -> str:
    m = re.search(r"test_([^/:]+)\.py", test["nodeid"])
    if m and m.group(1) != cp:
        return "regression"
    kw = set(test.get("keywords") or [])
    if "error" in kw:
        return "error"
    if "regression" in kw:
        return "regression"
    for marker, mc in (cfg.get("markers") or {}).items():
        if marker in kw:
            return str(mc.get("group", "functionality")).lower()
    return "functionality" if "functionality" in kw else "core"


def grade(name: str, cfg: dict, cp: str, snap: Path, out: Path) -> dict:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    g = Path(tempfile.mkdtemp(prefix="grade-", dir=SCRATCH))
    shutil.rmtree(g, ignore_errors=True)
    shutil.copytree(snap, g)
    tests = g / ".evaluation_tests"
    run_files = copy_tests(name, cfg, cp, tests)
    markers = ["error: error-handling tests", "functionality: non-core tests", "regression: prior tests"]
    markers += [f"{m}: {mc.get('description', m)}" for m, mc in (cfg.get("markers") or {}).items()
                if m not in ("error", "functionality", "regression")]
    (g / "pytest.ini").write_text("[pytest]\nmarkers =\n" + "".join(f"    {m}\n" for m in markers),
                                  encoding="utf-8")
    env_note = ""
    v, env_note = program_env(snap, g)
    entry = f"{posix(venv_python(v))} {posix(g / (cfg['entry_file'] + '.py'))}"
    py = venv_python(test_env(TEST_DEPS + list(cfg.get("test_dependencies") or [])))
    report = g / "report.json"
    cmd = [str(py), "-m", "pytest", f"--timeout={int(cfg.get('timeout') or 60)}", f"--entrypoint={entry}",
           f"--checkpoint={cp}", "--confcutdir=.evaluation_tests", "-p", "no:cacheprovider",
           "--json-report", f"--json-report-file={report}", "--json-report-omit=traceback",
           "--json-report-omit=streams", "--json-report-omit=log", "--json-report-omit=collectors",
           "--json-report-omit=warnings", "-q", *run_files]
    env = {**os.environ, **assets(name, cfg, tests), **LINUXLIKE}
    env.pop("VIRTUAL_ENV", None)
    try:
        p = subprocess.run(cmd, cwd=g, env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=3600)
        text = p.stdout[-200_000:] + p.stderr[-5000:]
    except subprocess.TimeoutExpired:
        text = "pytest timed out"
    (out / "pytest.txt").write_text(text, encoding="utf-8")
    tail = text[-1500:]
    results = json.loads(report.read_text(encoding="utf-8")).get("tests", []) if report.exists() else []
    drop = set(HOST["tests"].get(f"{name}/{cp}", []))
    results = [t for t in results if t.get("nodeid") not in drop]
    counts: dict[str, list[int]] = {}
    for t in results:
        c = counts.setdefault(group(t, cp, cfg), [0, 0])
        c[0] += t.get("outcome") == "passed"
        c[1] += 1

    def rate(groups) -> float:
        n = sum(counts.get(k, [0, 0])[1] for k in groups)
        return sum(counts.get(k, [0, 0])[0] for k in groups) / n if n else 0.0

    every = ("core", "functionality", "error", "regression")
    passed = sum(c[0] for c in counts.values())
    total = sum(c[1] for c in counts.values())
    shutil.rmtree(g, ignore_errors=True)
    return {"passed": passed, "total": total, "pass_rate": rate(every),
            "checkpoint_pass_rate": rate(("core", "functionality", "error")),
            "core_pass_rate": rate(("core",)), "groups": counts,
            "failed": [t["nodeid"].split("::")[-1] for t in results if t.get("outcome") != "passed"][:12],
            "grade_note": env_note or ("" if results else f"no test results: {tail[-300:]}")}


# -- runs ------------------------------------------------------------------------

def run_problem(name: str, harness: Path | None, out: Path, upto: int | None = None,
                start: Path | None = None, first: int = 1, log=print) -> list[dict]:
    """Run checkpoints `first`..`upto` of one problem; `start` is the work dir to resume from."""
    cfg = config(name)
    order = checkpoints(cfg)[:upto] if upto else checkpoints(cfg)
    root = out / name
    # The work dir lives away from the run dir: the agent must not find the graded outputs.
    tmp = Path(tempfile.mkdtemp(prefix="ghscb-"))
    ws = tmp / name
    if start is not None:
        shutil.copytree(start, ws)
    else:
        ws.mkdir(parents=True)
    install_harness(harness, ws)
    materialize(name, cfg, ws)
    try:
        return checkpoint_rows(name, cfg, order, ws, root, first, log)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def checkpoint_rows(name: str, cfg: dict, order: list[str], ws: Path, root: Path, first: int, log) -> list[dict]:
    rows = []
    for idx, cp in enumerate(order, 1):
        if idx < first:
            continue
        cdir = root / cp
        cdir.mkdir(parents=True, exist_ok=True)
        agent = run_agent(ws, prompt(name, cfg, cp, first=idx == 1), cdir)
        # Assets stay out of the snapshot: they are big, and every run copies them in again.
        snapshot(ws, cdir / "snapshot", asset_tops(cfg))
        try:
            res = grade(name, cfg, cp, cdir / "snapshot", cdir)
            state = "ran"
        except Exception as e:
            res, state = {"grade_note": f"{type(e).__name__}: {e}"}, "error"
        row = {"problem": name, "checkpoint": cp, "idx": idx, "state": state, **agent, **res}
        (cdir / "result.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
        log(f"{name} {cp}: {res.get('passed', '-')}/{res.get('total', '-')} | "
            f"{agent['agent_status']} | {agent['steps']} steps | ${agent['cost']:.3f} | {agent['agent_seconds']:.0f}s")
        rows.append(row)
    return rows


def run(names: list[str], harness: Path | None, out: Path, workers: int, upto: int | None = None,
        starts: dict[str, Path] | None = None, first: int = 1, log=print) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    results = out / "checkpoint_results.jsonl"
    # A problem's rows land only when it finished, so a rerun into the same out
    # dir resumes a killed run: it keeps those problems and runs the rest.
    done: dict[str, list[dict]] = {}
    if results.exists():
        for line in results.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.setdefault(r["problem"], []).append(r)

    def one(n: str) -> list[dict]:
        if n in done:
            log(f"{n}: kept from the earlier pass")
            return done[n]
        shutil.rmtree(out / n, ignore_errors=True)
        try:
            rows = run_problem(n, harness, out, upto, (starts or {}).get(n), first, log)
        except Exception as e:
            log(f"{n}: crashed: {type(e).__name__}: {e}")
            rows = []
        with open(results, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        return rows

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        return [r for rows in pool.map(one, names) for r in rows]


def reference(names: list[str], workers: int) -> None:
    """Grade SCB's reference solutions: a problem whose own solution fails here cannot run on this host."""
    out = CACHE / "reference"

    def one(n: str) -> str:
        cfg = config(n)
        lines = []
        for cp in checkpoints(cfg):
            sol = PROBLEMS / n / "solutions" / cp
            d = out / n / cp
            d.mkdir(parents=True, exist_ok=True)
            try:
                r = grade(n, cfg, cp, sol, d)
                lines.append(f"{r['passed']}/{r['total']}" + (f" ({' '.join(r['grade_note'].split())[:80]})" if r["grade_note"] else ""))
            except Exception as e:
                lines.append(f"ERR {type(e).__name__}: {str(e)[:80]}")
        line = f"{n}: " + " | ".join(lines)
        print(line, flush=True)
        return line

    summary = out / "summary.txt"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(one, names):
            old = summary.read_text(encoding="utf-8").splitlines() if summary.exists() else []
            keep = [x for x in old if x.partition(": ")[0] != line.partition(": ")[0]]
            summary.write_text("".join(x + "\n" for x in sorted(keep + [line])), encoding="utf-8")


def failed_ids(pytest_txt: str) -> list[str]:
    return sorted({m.group(2).split(" - ")[0].strip()
                   for m in re.finditer(r"^(FAILED|ERROR) (\S.*)$", pytest_txt, re.M)})


def hostskip(min_rate: float = 0.9) -> None:
    """Write host_skip.json: problems whose reference passes < min_rate here, and the tests it fails."""
    problems, tests = {}, {}
    for line in (CACHE / "reference" / "summary.txt").read_text(encoding="utf-8").splitlines():
        n, _, rest = line.partition(": ")
        cells = rest.split(" | ")
        passed = total = 0
        for cell in cells:
            m = re.match(r"(\d+)/(\d+)", cell)
            if m:
                passed, total = passed + int(m[1]), total + int(m[2])
        if any(not re.match(r"\d+/\d+", c) for c in cells) or not total or passed / total < min_rate:
            problems[n] = f"reference: {rest[:160]}"
            continue
        for cp in checkpoints(config(n)):
            txt = CACHE / "reference" / n / cp / "pytest.txt"
            ids = failed_ids(txt.read_text(encoding="utf-8")) if txt.exists() else []
            if ids:
                tests[f"{n}/{cp}"] = ids
    HOST_FILE.write_text(json.dumps({"problems": problems, "tests": tests}, indent=1) + "\n", encoding="utf-8")
    print(f"{len(problems)} problems skipped, {sum(map(len, tests.values()))} tests dropped")


def main(argv: list[str]) -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["reference", "run", "hostskip"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--upto", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--harness")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    names = a.names or [n for split in json.loads((HERE / "splits.json").read_text()).values() for n in split]
    if a.cmd == "hostskip":
        return hostskip()
    if a.cmd == "reference":
        return reference(names, a.workers)
    out = Path(a.out) if a.out else HERE / ".runs" / f"local-{time.strftime('%Y%m%dT%H%M%S')}"
    rows = run(names, Path(a.harness) if a.harness else None, out, a.workers, a.upto)
    print(f"{out}: {sum(r.get('pass_rate', 0) >= 1 for r in rows)}/{len(rows)} solved, "
          f"${sum(r['cost'] for r in rows):.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
