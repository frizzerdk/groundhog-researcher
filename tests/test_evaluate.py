from pathlib import Path

import pytest

from groundhog.base.task import Output, Stage, StageFailed, Task
from groundhog.core.evaluate import (InProcessRunner, SubprocessRunner, candidate_files, glob_match,
                                     is_candidate, readings_from, run_ladder)


def candidate(tmp_path: Path, text: str, **extra: str) -> Path:
    d = tmp_path / "cand"
    d.mkdir(exist_ok=True)
    (d / "solution.py").write_text(text, encoding="utf-8")
    for rel, content in extra.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return d


@pytest.mark.parametrize("runner", [InProcessRunner(), SubprocessRunner()], ids=["inprocess", "subprocess"])
def test_full_ladder_ok(task, tmp_path, runner):
    out = run_ladder(task, candidate(tmp_path, "VALUE = 0.7\n"), through="test", runner=runner)
    assert [o.stage for o in out] == ["smoke", "val", "test"]
    assert all(o.ok for o in out)
    val = out[1]
    assert val.readings["value"].value == 0.7
    assert val.readings["value"].unit == "points"
    assert val.readings["n"].value == 4
    assert val.protocol.stage == "val"


@pytest.mark.parametrize("runner", [InProcessRunner(), SubprocessRunner()], ids=["inprocess", "subprocess"])
def test_ladder_stops_at_first_failure_and_keeps_partial_readings(task, tmp_path, runner):
    out = run_ladder(task, candidate(tmp_path, "VALUE = 1\nFAIL_VAL = True\n"), through="test",
                     runner=runner)
    assert [o.stage for o in out] == ["smoke", "val"]
    assert out[0].ok and not out[1].ok
    assert out[1].errors[0] == "val refused"
    assert out[1].readings["partial"].value == 1.0


@pytest.mark.parametrize("runner", [InProcessRunner(), SubprocessRunner()], ids=["inprocess", "subprocess"])
def test_exceptions_are_captured(task, tmp_path, runner):
    out = run_ladder(task, candidate(tmp_path, "VALUE = undefined_name\n"), through="val", runner=runner)
    assert [o.stage for o in out] == ["smoke"]
    errs = out[0].errors
    assert errs[0].startswith("NameError")
    assert "Traceback" in errs[1]


def test_subprocess_runner_timeout(task, tmp_path):
    task.stage("smoke").timeout_s = 1.0
    out = run_ladder(task, candidate(tmp_path, "VALUE = 1\nSLEEP = 20\n"), through="val",
                     runner=SubprocessRunner())
    assert len(out) == 1
    assert out[0].errors[0].startswith("timeout")


POOL_TASK = '''\
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from groundhog.base.task import Data, Split, Stage, Task

DATA = Path(__file__).resolve().parent / "data"


def square(x):
    return x * x


def pooled(candidate, ctx):
    with ProcessPoolExecutor(max_workers=2) as pool:
        return {"sum": sum(pool.map(square, range(5)))}


task = Task(name="pool", context="", candidate=["solution.py"],
            data=Data(splits=[Split("train", [DATA / "train.txt"])], root=DATA),
            stages=[Stage("pooled", pooled, split="train")], source=Path(__file__))
'''


def test_subprocess_runner_lets_a_stage_use_a_process_pool(tmp_path):
    from conftest import load_module, write_task
    path = write_task(tmp_path / "pooltask")
    path.write_text(POOL_TASK, encoding="utf-8")
    task = load_module(path).task
    out = run_ladder(task, candidate(tmp_path, "VALUE = 1\n"), through="pooled", runner=SubprocessRunner())
    assert out[0].ok, out[0].errors
    assert out[0].readings["sum"].value == 30


def test_only_candidate_files_reach_the_stage(task, tmp_path):
    cand = candidate(tmp_path, "VALUE = 1\n", **{"notes.txt": "n", "sub/extra.py": "x = 1",
                                                ".attempt/ledger.jsonl": "{}"})
    out = run_ladder(task, cand, through="smoke", runner=InProcessRunner())
    assert out[0].readings["files"].value == "solution.py"


def test_glob_match_semantics():
    assert glob_match("a.py", "**/*.py")
    assert glob_match("x/y/a.py", "**/*.py")
    assert not glob_match("a.pyc", "**/*.py")
    assert glob_match("a.py", "*.py")
    assert not glob_match("x/a.py", "*.py")
    assert glob_match("src/a.py", "src/*.py")
    assert not glob_match("src/x/a.py", "src/*.py")
    assert glob_match("src/x/a.py", "src/**")
    assert glob_match("a1.py", "a?.py")
    assert not glob_match("a/.py", "a?.py")
    assert glob_match("a+b.py", "a+b.py")


def test_is_candidate_and_candidate_files(tmp_path):
    task = Task(name="t", stages=[Stage("s", lambda c, ctx: {})], candidate=["**/*.py"],
                ignore=["tests/*"])
    assert is_candidate(task, "pkg/mod.py")
    assert not is_candidate(task, "tests/test_mod.py")
    assert not is_candidate(task, "notes.md")
    for rel in ("main.py", "pkg/mod.py", "tests/t.py", "readme.md", ".attempt/x.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("", encoding="utf-8")
    assert candidate_files(task, tmp_path) == ["main.py", "pkg/mod.py"]


def test_readings_from_applies_declarations_and_infers_types():
    r = readings_from({"acc": 0.5, "ok": True, "msg": "hi", "arr": [1, 2]},
                      {"acc": Output("accuracy", "fraction")})
    assert (r["acc"].label, r["acc"].unit, r["acc"].type) == ("accuracy", "fraction", "number")
    assert r["ok"].type == "bool"
    assert r["msg"].type == "text"
    assert r["arr"].type == "json"


def test_stage_failed_carries_readings():
    e = StageFailed("why", {"a": 1})
    assert e.reason == "why" and e.readings == {"a": 1} and str(e) == "why"
