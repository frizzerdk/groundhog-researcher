import sys

import pytest

from conftest import load_module
from groundhog.base.task import Data, Split, Stage
from groundhog.core.fingerprint import evaluator_fingerprint, paths_hash, protocol_for

BASE = """\
TIME_LIMIT = 5


def helper(x):
    return x * 2


def unrelated():
    return "not used by the stage"


def stage(candidate, ctx):
    return {"v": helper(TIME_LIMIT)}
"""


@pytest.fixture
def fp(tmp_path):
    loaded = []

    def fingerprint(source: str, newline: str = "\n") -> str:
        d = tmp_path / f"mod{len(loaded)}"
        d.mkdir()
        p = d / "evalmod.py"
        p.write_bytes(source.replace("\n", newline).encode("utf-8"))
        mod = load_module(p)
        loaded.append(mod.__name__)
        return evaluator_fingerprint(Stage("s", mod.stage))

    yield fingerprint
    for name in loaded:
        sys.modules.pop(name, None)


def test_stable_when_unrelated_module_code_changes(fp):
    changed = (BASE.replace("TIME_LIMIT = 5", "TIME_LIMIT = 50")
               .replace('"not used by the stage"', '"edited"') + "\nEXTRA = [1, 2, 3]\n")
    assert fp(BASE) == fp(changed)


def test_changes_when_stage_fn_changes(fp):
    assert fp(BASE) != fp(BASE.replace('{"v": helper(TIME_LIMIT)}', '{"v": helper(TIME_LIMIT) + 1}'))


def test_changes_when_called_helper_changes(fp):
    assert fp(BASE) != fp(BASE.replace("return x * 2", "return x * 3"))


def test_crlf_and_lf_source_give_same_fingerprint(fp):
    assert fp(BASE, "\n") == fp(BASE, "\r\n")


def test_declared_helper_files_count(tmp_path):
    helper = tmp_path / "helper.txt"
    helper.write_text("a", encoding="utf-8")

    def fn(c, ctx):
        return {}

    before = evaluator_fingerprint(Stage("s", fn, helpers=[helper]))
    helper.write_text("bb", encoding="utf-8")
    assert evaluator_fingerprint(Stage("s", fn, helpers=[helper])) != before


def test_data_fingerprint_follows_split_files(tmp_path):
    split_file = tmp_path / "val.txt"
    other_file = tmp_path / "train.txt"
    split_file.write_text("1 2 3", encoding="utf-8")
    other_file.write_text("x", encoding="utf-8")
    data = Data(splits=[Split("val", [split_file]), Split("train", [other_file])])
    stage = Stage("val", lambda c, ctx: {}, split="val")

    p1, detail = protocol_for(stage, data)
    assert detail["split"] == "val"
    other_file.write_text("changed train", encoding="utf-8")
    assert protocol_for(stage, data)[0].data == p1.data
    split_file.write_text("1 2 3 4", encoding="utf-8")
    p2 = protocol_for(stage, data)[0]
    assert p2.data != p1.data
    assert (p2.evaluator, p2.settings, p2.libs) == (p1.evaluator, p1.settings, p1.libs)


def test_settings_fingerprint_and_directory_hash(tmp_path):
    fn = lambda c, ctx: {}  # noqa: E731
    a = protocol_for(Stage("s", fn, settings={"k": 1}), Data())[0]
    b = protocol_for(Stage("s", fn, settings={"k": 2}), Data())[0]
    assert a.settings != b.settings

    d = tmp_path / "split"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "x.txt").write_text("1", encoding="utf-8")
    h1 = paths_hash([d])
    (d / "sub" / "y.txt").write_text("2", encoding="utf-8")
    assert paths_hash([d]) != h1
    assert paths_hash([tmp_path / "missing"]) == paths_hash([tmp_path / "missing"])


def test_file_hash_sees_a_same_size_rewrite_in_one_tick(tmp_path):
    import os
    from groundhog.core.fingerprint import file_hash
    f = tmp_path / "a.txt"
    f.write_text("aaaa", encoding="utf-8")
    st = f.stat()
    first = file_hash(f)
    f.write_text("bbbb", encoding="utf-8")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert file_hash(f) != first
