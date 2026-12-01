import subprocess

import pytest

from conftest import make_attempt
from groundhog.cli import main
from groundhog.core.run import Run
from groundhog.core.sync import Sync, SyncError


@pytest.fixture
def remote(tmp_path):
    url = tmp_path / "record-remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(url)], check=True)
    return str(url)


def pc(tmp_path, task, name, remote):
    run = Run(task, tmp_path / name)
    Sync(run).remote(remote)
    return run


def record(run):
    return (sorted(a.id for a in run.history),
            sorted(m.id for m in run.store.all(include_sealed=True)),
            run.working_stage)


def test_sync_needs_a_remote(run):
    assert Sync(run).remote() is None
    with pytest.raises(SyncError, match="no record remote"):
        Sync(run).sync()


def test_a_second_pc_gets_the_whole_record_and_can_build_on_it(tmp_path, task, remote):
    a = pc(tmp_path, task, "a", remote)
    first = make_attempt(a, value=0.3)
    make_attempt(a, value=0.6, parent=first.id)
    a.raise_working_stage("val")
    a.measure(first.id, through="test", steering=False)
    a.learnings.anchor("big values", "Try a larger VALUE.")
    sent = Sync(a).sync()
    assert sent["pushed"] == 2 and sent["fetched"] == 0

    b = pc(tmp_path, task, "b", remote)
    got = Sync(b).sync()
    assert got["fetched"] == 2 and got["pushed"] == 0 and got["stage"] == "val"
    assert record(b) == record(a)
    assert [x.seq for x in b.history] == [1, 2]
    assert b.views().best("val")[0].id == a.views().best("val")[0].id
    assert "big values" in str(b.learnings.get())
    assert any(m.sealed for m in b.store.all(include_sealed=True))

    third = make_attempt(b, value=0.9, parent=b.history.get("2").id)
    assert third.seq == 3 and b.history.read(third.id, "solution.py") == b"VALUE = 0.9\n"
    Sync(b).sync()
    assert Sync(a).sync()["fetched"] == 1
    assert record(a) == record(b) and a.views().best("val")[0].id == third.id


def test_two_pcs_that_work_at_the_same_time_share_a_number(tmp_path, task, remote):
    a, b = pc(tmp_path, task, "a", remote), pc(tmp_path, task, "b", remote)
    base = make_attempt(a, value=0.3)
    Sync(a).sync()
    Sync(b).sync()
    on_a = make_attempt(a, value=0.4, parent=base.id)
    on_b = make_attempt(b, value=0.5, parent=base.id)
    assert on_a.seq == on_b.seq == 2 and on_a.id != on_b.id
    Sync(a).sync()
    Sync(b).sync()
    Sync(a).sync()
    assert record(a) == record(b) and len(list(a.history)) == 3
    with pytest.raises(KeyError, match="made on different PCs"):
        a.history.get("2")
    assert a.history.get(on_b.id[:10]).id == on_b.id
    assert make_attempt(a, value=0.7, parent=on_b.id).seq == 3


def test_sync_twice_changes_nothing_and_sealed_can_stay_home(tmp_path, task, remote):
    a = pc(tmp_path, task, "a", remote)
    first = make_attempt(a, value=0.3)
    a.measure(first.id, through="test", steering=False)
    Sync(a).sync(sealed=False)
    heads = subprocess.run(["git", "--git-dir", remote, "for-each-ref", "--format=%(refname) %(objectname)"],
                           capture_output=True, text=True, check=True).stdout
    assert "refs/heads/record" in heads and "refs/heads/sealed" not in heads
    again = Sync(a).sync(sealed=False)
    assert again == {"measurements": 0, "events": 0, "stage": None, "pushed": 0, "fetched": 0}
    assert heads == subprocess.run(["git", "--git-dir", remote, "for-each-ref",
                                    "--format=%(refname) %(objectname)"],
                                   capture_output=True, text=True, check=True).stdout
    b = pc(tmp_path, task, "b", remote)
    Sync(b).sync()
    assert not any(m.sealed for m in b.store.all(include_sealed=True))


def test_remote_and_sync_from_the_command_line(task_file, run, remote, capsys):
    ghg = ["--task", str(task_file), "--run-dir", str(run.path)]
    main([*ghg, "remote"])
    assert "no record remote" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not synced: no record remote"):
        main([*ghg, "sync"])
    main([*ghg, "remote", remote])
    make_attempt(run, value=0.5)
    main([*ghg, "sync"])
    out = capsys.readouterr().out
    assert "1 sent" in out and "1 attempts in the record" in out


def test_measurements_name_their_pc(run):
    a = make_attempt(run, value=0.5)
    [m] = [m for m in run.store.for_attempt(a.id) if m.stage == "val"]
    assert m.machine["host"] and len(m.machine["id"]) == 8 and "cores" in m.machine


def test_attempts_measured_elsewhere_are_named_and_can_be_measured_here(tmp_path, task_file, task, remote, capsys):
    a = pc(tmp_path, task, "a", remote)
    make_attempt(a, value=0.3)
    Sync(a).sync()
    for p in (a.root / "measurements" / "open").glob("*/*/*.json"):
        p.write_text(p.read_text(encoding="utf-8").replace('"libs": "', '"libs": "other-pc-'), encoding="utf-8")
    ghg = ["--task", str(task_file), "--run-dir", str(a.path)]
    main([*ghg, "stage", "val"])
    main([*ghg, "status"])
    out = capsys.readouterr().out
    assert "(no scored attempts at stage val)" in out and "1 attempts are not in the ranking" in out
    main([*ghg, "eval", "unranked"])
    assert "[1/1]" in capsys.readouterr().out
    main([*ghg, "status"])
    out = capsys.readouterr().out
    assert "not in the ranking" not in out and "| 0.3 " in out


def test_a_number_that_two_attempts_share_gives_a_clear_message(tmp_path, task_file, task, remote):
    a, b = pc(tmp_path, task, "a", remote), pc(tmp_path, task, "b", remote)
    make_attempt(a, value=0.3)
    make_attempt(b, value=0.4)
    Sync(a).sync()
    Sync(b).sync()
    with pytest.raises(SystemExit, match="#1 is 2 attempts, made on different PCs; use an id"):
        main(["--task", str(task_file), "--run-dir", str(b.path), "show", "1"])


def test_a_pc_passes_on_attempts_it_got_from_another_remote(tmp_path, task, remote):
    a, b = pc(tmp_path, task, "a", remote), pc(tmp_path, task, "b", remote)
    made = make_attempt(a, value=0.3)
    Sync(a).sync()
    Sync(b).sync()
    second = tmp_path / "second-remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(second)], check=True)
    Sync(b).remote(str(second))
    assert Sync(b).sync()["pushed"] == 1
    c = pc(tmp_path, task, "c", str(second))
    Sync(c).sync()
    assert record(c) == record(a) and c.history.get("1").id == made.id


def test_identity_is_groundhog_until_it_is_set(tmp_path, task, remote):
    a = pc(tmp_path, task, "a", remote)
    first = make_attempt(a, value=0.3)
    assert a.history.identity("Ada Lovelace <ada@example.com>") == "Ada Lovelace <ada@example.com>"
    second = make_attempt(a, value=0.4)
    Sync(a).sync()

    def author(rev):
        return subprocess.run(["git", "--git-dir", str(remote), "log", "-1", "--format=%an <%ae>", rev],
                              capture_output=True, text=True, check=True).stdout.strip()

    assert author(first.id) == "groundhog <groundhog@localhost>"
    assert author(second.id) == author("record") == "Ada Lovelace <ada@example.com>"
    with pytest.raises(ValueError):
        a.history.identity("no mail")
    assert a.history.identity("") == "groundhog <groundhog@localhost>"
