import pytest

from groundhog.base.measurement import Measurement, Protocol, Reading, SameAs
from groundhog.core.measurements import FileMeasurementStore

PROTO = Protocol(stage="val", evaluator="e1", settings="s1", data="d1", libs="l1")


def m(mid, attempt="aa11", started="2026-01-01T00:00:00", sealed=False, stage="val", value=1.0):
    proto = Protocol(stage, PROTO.evaluator, PROTO.settings, PROTO.data, PROTO.libs)
    return Measurement(id=mid, attempt=attempt, protocol=proto,
                       readings={"value": Reading(value, "value", "pts")}, started=started,
                       sealed=sealed)


@pytest.fixture
def store(tmp_path):
    return FileMeasurementStore(tmp_path / "ms")


def test_add_all_orders_by_start_then_id(store):
    store.add(m("m3", started="2026-01-03"))
    store.add(m("m1", started="2026-01-01"))
    store.add(m("m2b", started="2026-01-02"))
    store.add(m("m2a", started="2026-01-02", attempt="bb22"))
    assert [x.id for x in store.all()] == ["m1", "m2a", "m2b", "m3"]


def test_round_trip_keeps_readings_and_protocol(store):
    store.add(m("m1", value=0.25))
    got = next(iter(FileMeasurementStore(store.root).all()))
    assert got.protocol == PROTO
    assert got.readings["value"] == Reading(0.25, "value", "pts")
    assert got.values() == {"value": 0.25}
    assert got.ok and got.stage == "val"


def test_duplicate_id_refused(store):
    store.add(m("m1"))
    with pytest.raises(FileExistsError):
        store.add(m("m1", value=2.0))
    assert [x.values()["value"] for x in store.all()] == [1.0]


def test_sealed_kept_apart(store):
    store.add(m("open1"))
    store.add(m("sealed1", sealed=True, stage="test"))
    assert [x.id for x in store.all()] == ["open1"]
    assert {x.id for x in store.all(include_sealed=True)} == {"open1", "sealed1"}
    assert (store.root / "sealed").exists()
    assert not any((store.root / "open").rglob("sealed1.json"))
    assert store.for_stage("test") == []
    assert [x.id for x in store.for_stage("test", include_sealed=True)] == ["sealed1"]
    assert [x.id for x in store.for_attempt("aa11")] == ["open1"]
    assert [x.id for x in store.for_attempt("aa11", stage="test", include_sealed=True)] == ["sealed1"]


def test_same_as_declarations(store):
    assert store.same_as() == []
    s1 = SameAs("evaluator", "old", "new", "refactor only")
    s2 = SameAs("data", "d1", "d2", "re-encoded file")
    store.declare_same(s1)
    store.declare_same(s2)
    assert FileMeasurementStore(store.root).same_as() == [s1, s2]
