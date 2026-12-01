import random
import warnings

import pytest

from conftest import make_attempt
from groundhog.core.run import CapError
from groundhog.core.select import RankWeighted
from groundhog.core.toolkit import Toolkit
from groundhog.core.tools import _files_text, attempt_tools, first_line, ranking_text


def tools_for(run, ws):
    return {t.name: t.fn for t in attempt_tools(run, ws)}


def test_attempt_tools(run):
    a = make_attempt(run, value=0.4, direction="constant\nsecond line")
    ws = run.start(parent=a.id)
    t = tools_for(run, ws)

    out = t["eval"]([])
    assert "[smoke]" in out and "[val] score=0.4" in out
    with pytest.raises(CapError):
        t["eval"](["test"])

    board = t["attempts"]([])
    assert f"#{a.seq}" in board and "constant" in board and "second line" not in board
    shown = t["show"]([a.short])
    assert "core direction:" in shown and "measurement" in shown and "solution.py" in shown
    assert t["show"]([a.id, "solution.py"]) == "VALUE = 0.4\n"
    assert t["show"]([]).startswith("usage")

    assert t["note"](["bigger", "VALUE"]) == "note recorded"
    assert t["note"]([]).startswith("usage")
    assert [e["payload"]["text"] for e in ws.log.events() if e["kind"] == "note"] == ["bigger VALUE"]

    assert "declared" in t["direction-change"](["new", "idea"])
    assert ws.state["direction_change"] == "new idea"
    assert t["learnings"]([]) == "(no learnings yet)"
    ws.abort()


def test_ranking_text_without_scores(run):
    assert ranking_text(run) == "(no scored attempts at stage val)"


def test_files_text_groups_folders():
    files = ["solution.py"] + [f"packings/n{i:04d}.csv" for i in range(500)]
    assert _files_text(files) == "solution.py, packings/ (500 files)"
    assert _files_text([f"f{i}.py" for i in range(45)], limit=40).endswith("f39.py, ... 5 more")


def test_first_line():
    assert first_line("") == ""
    assert first_line("  a\nb") == "a"
    assert first_line("x" * 100, 10) == "xxxxxxx..."


def test_rank_weighted_picks_leaders(run):
    assert RankWeighted().pick(run.views(), "val", random.Random(0)) is None
    a = make_attempt(run, value=0.2)
    b = make_attempt(run, value=0.9)
    views = run.views()
    picks = {RankWeighted(power=50, explore=0).pick(views, "val", random.Random(i)).id for i in range(10)}
    assert picks == {b.id}
    assert RankWeighted(top_k=1, explore=1).pick(views, "val", random.Random(0)).id == b.id
    assert a.id in {RankWeighted(explore=1).pick(views, "val", random.Random(i)).id for i in range(30)}


def test_toolkit_override_warning_and_has():
    tk = Toolkit(a=1, b=None)
    assert tk.has("a") and not tk.has("b") and not tk.has("a", "missing")
    with pytest.warns(UserWarning, match="overriding 'a'"):
        tk.a = 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tk._private = 1
        tk._private = 2
        tk.new = 3
