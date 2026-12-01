import subprocess
from pathlib import Path

import pytest

from groundhog.base.history import DONE, FAILED, Commit
from groundhog.core.githistory import RECORD_DIR, GitHistory


def git(h: GitHistory, *args: str) -> str:
    return subprocess.run(["git", "--git-dir", str(h.git_dir), *args], capture_output=True,
                          text=True, check=True).stdout.strip()


def commit_files(h: GitHistory, files: dict, parent=None, label=None, name="a", status=DONE):
    ws = h.open_workspace(parent, label or f"w{len(h) + 1}")
    for rel, content in files.items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    rels = [Path(r) for r in files]
    a = h.commit(ws, parent, Commit(name=name, status=status, producer="t", core_direction="dir"), rels)
    h.discard_workspace(ws)
    return a


@pytest.fixture
def h(tmp_path) -> GitHistory:
    return GitHistory(tmp_path / "hist")


def test_commit_records_meta_and_parent_chain(h):
    a = commit_files(h, {"solution.py": "x = 1\n"}, name="first")
    b = commit_files(h, {"solution.py": "x = 2\n"}, parent=a.id, name="second", status=FAILED)
    assert (a.seq, a.parent, a.name, a.status) == (1, None, "first", DONE)
    assert (b.seq, b.parent, b.status) == (2, a.id, FAILED)
    assert git(h, "rev-parse", f"{b.id}^") == a.id
    assert git(h, "rev-parse", "refs/attempts/1") == a.id
    assert git(h, "rev-parse", "refs/attempts/2") == b.id
    assert [x.id for x in h.lineage(b.id)] == [b.id, a.id]
    assert [x.id for x in h.children(a.id)] == [b.id]


def test_seq_continues_across_instances(h, tmp_path):
    a = commit_files(h, {"f.txt": "1"})
    h2 = GitHistory(tmp_path / "hist")
    b = commit_files(h2, {"f.txt": "2"}, parent=a.id)
    assert b.seq == 2
    reloaded = list(GitHistory(tmp_path / "hist"))
    assert [(x.seq, x.name, x.core_direction) for x in reloaded] == [(1, "a", "dir"), (2, "a", "dir")]
    assert reloaded[1].parent == a.id


def test_get_by_id_prefix_and_seq(h):
    a = commit_files(h, {"f.txt": "1"})
    b = commit_files(h, {"f.txt": "2"}, parent=a.id)
    fresh = GitHistory(h.root)
    assert fresh.get(a.id).id == a.id
    assert fresh.get(b.id[:12]).id == b.id
    assert fresh.get("#2").id == b.id
    assert fresh.get(" #1 ").id == a.id
    with pytest.raises(KeyError):
        fresh.get("#7")
    with pytest.raises(KeyError):
        fresh.get("zzzz")


def test_files_read_and_materialize_exclude_record(h, tmp_path):
    a = commit_files(h, {"solution.py": "x = 1\n", "notes/readme.md": "hi"})
    files = h.files(a.id)
    assert {"solution.py", "notes/readme.md", f"{RECORD_DIR}/meta.json"} <= set(files)
    assert h.read(a.id, "notes/readme.md") == b"hi"
    with pytest.raises(FileNotFoundError):
        h.read(a.id, "nope.txt")

    plain = h.materialize(a.id, tmp_path / "m1")
    got = sorted(p.relative_to(plain).as_posix() for p in plain.rglob("*") if p.is_file())
    assert got == ["notes/readme.md", "solution.py"]

    full = h.materialize(a.id, tmp_path / "m2", include_record=True)
    assert (full / RECORD_DIR / "meta.json").exists()


def test_large_files_go_to_blob_store(tmp_path):
    h = GitHistory(tmp_path / "hist", max_git_bytes=10)
    big = bytes(range(256)) * 4
    a = commit_files(h, {"small.txt": "tiny", "data/big.bin": big})
    tree = git(h, "ls-tree", "-r", "--name-only", a.id).splitlines()
    assert "data/big.bin" not in tree
    assert f"{RECORD_DIR}/blobs.json" in tree
    assert "data/big.bin" in h.files(a.id)
    assert h.read(a.id, "data/big.bin") == big
    assert len(list((tmp_path / "hist" / "blobs").rglob("*"))) >= 1
    out = h.materialize(a.id, tmp_path / "m")
    assert (out / "data" / "big.bin").read_bytes() == big
    assert (out / "small.txt").read_bytes() == b"tiny"
    assert not (out / RECORD_DIR).exists()


def test_workspaces_are_plain_dirs(h):
    a = commit_files(h, {"solution.py": "x = 1\n"})
    ws = h.open_workspace(a.id, "child")
    assert ws.is_dir()
    assert not (ws / ".git").exists()
    assert not (ws / RECORD_DIR).exists()
    assert (ws / "solution.py").read_text(encoding="utf-8") == "x = 1\n"
    assert ws in h.open_workspaces()
    with pytest.raises(FileExistsError):
        h.open_workspace(a.id, "child")
    h.discard_workspace(ws)
    assert not ws.exists()


def test_binary_crlf_empty_and_unicode_round_trip_byte_exact(h, tmp_path):
    files = {
        "bin.dat": bytes(range(256)) + b"\x00\r\n\x00",
        "crlf.txt": b"line one\r\nline two\r\n",
        "mixed.txt": b"a\nb\r\nc\r",
        "empty.txt": b"",
        "déjà/über.txt": "été\n".encode("utf-8"),
    }
    a = commit_files(h, files)
    for rel, content in files.items():
        assert h.read(a.id, rel) == content
    out = h.materialize(a.id, tmp_path / "m")
    for rel, content in files.items():
        assert (out / rel).read_bytes() == content
