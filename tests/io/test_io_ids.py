"""Event numbers for integer-id formats (aseis.io._ids, number_events) and
the writers of those formats refusing other ids."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import aseis.io as aio
from aseis.core import EventTables, to_tables
from aseis.hypodd import io as hio
from aseis.io._ids import event_numbers, integer_ids
from aseis.testing import make_synthetic_dataset


def test_integer_ids_keep_their_number():
    got = event_numbers(["12", "smi:a", "3", "007", "smi:a", "+1", "0"])
    assert got == {"12": 12, "smi:a": 13, "3": 3, "007": 14, "+1": 15, "0": 0}
    assert event_numbers([]) == {}
    assert event_numbers(["a", "b"]) == {"a": 1, "b": 2}


def test_limits_and_types():
    assert event_numbers(["999", "x"], max_number=1000) == {"999": 999, "x": 1000}
    # a number past the limit is numbered like any text id
    assert event_numbers(["5000", "1"], max_number=10) == {"1": 1, "5000": 2}
    with pytest.raises(ValueError, match="past the largest"):
        event_numbers(["10", "x"], max_number=10)
    with pytest.raises(TypeError, match="text"):
        event_numbers([1])


@given(st.lists(st.one_of(st.integers(0, 50).map(str), st.text(max_size=4))))
def test_numbers_are_unique_and_keep_integers(ids):
    got = event_numbers(ids)
    assert set(got) == set(ids)
    assert len(set(got.values())) == len(got)
    for i, n in got.items():
        if i.isdecimal() and str(int(i)) == i:
            assert n == int(i)


# ----------------------------------------------------------- number_events


def _tables() -> EventTables:
    ds = make_synthetic_dataset(n_events=3, n_stations=4)
    tables = to_tables(ds.catalog)
    ids = tables.events["event_id"].tolist()
    new = dict(zip(ids, ["smi:local/a", "12", "007"], strict=True))
    frames = {
        name: df.assign(event_id=pd.array(df["event_id"].map(new), dtype="str"))
        for name, df in tables.as_dict().items()
    }
    return EventTables(**frames)


def test_number_events_numbers_every_table():
    tables = _tables()
    before = {k: v.copy(deep=True) for k, v in tables.as_dict().items()}
    numbered, mapping = aio.number_events(tables)
    assert mapping == {"smi:local/a": 13, "12": 12, "007": 14}
    text = {k: str(v) for k, v in mapping.items()}
    for name, df in tables.as_dict().items():
        got = numbered.as_dict()[name]
        assert got["event_id"].dtype == "str"
        assert got["event_id"].tolist() == [text[i] for i in df["event_id"]]
        pd.testing.assert_frame_equal(
            got.drop(columns="event_id"), df.drop(columns="event_id")
        )
        # the input is untouched
        pd.testing.assert_frame_equal(df, before[name])
    assert len(numbered.picks) and len(numbered.origins)
    # stable: numbering numbered tables changes nothing
    again, same = aio.number_events(numbered)
    assert same == {v: int(v) for v in text.values()}
    for name, df in numbered.as_dict().items():
        pd.testing.assert_frame_equal(again.as_dict()[name], df)


def test_number_events_takes_catalogs():
    ds = make_synthetic_dataset(n_events=2, n_stations=4)
    numbered, mapping = aio.number_events(ds.catalog)
    assert sorted(mapping.values()) == [1, 2]
    assert set(numbered.events["event_id"]) == {"1", "2"}
    empty, none = aio.number_events(EventTables())
    assert none == {} and empty.events.empty


def test_integer_ids():
    assert integer_ids(np.array([3, -1]), "id").tolist() == [3, -1]
    assert integer_ids(pd.Series(["3", "0"], dtype="str"), "id").tolist() == [3, 0]
    assert integer_ids([4.0, 5, np.int32(6)], "id").tolist() == [4, 5, 6]
    with pytest.raises(ValueError, match="event id 9223372036854775808"):
        integer_ids(np.array([2**63], dtype="uint64"), "id")
    assert integer_ids(np.array([7], dtype="uint8"), "id").tolist() == [7]
    for bad in ("smi:a", "007", "+1", " 1", 1.5, float("nan"), True, None, 2**64):
        with pytest.raises(ValueError, match=r"aseis\.io\.number_events"):
            integer_ids(["1", bad], "id")


def test_hypodd_writers_refuse_text_ids(tmp_path):
    """The HypoDD writers write integer ids (or their decimal text) and
    refuse others, pointing to number_events; they never number events."""
    events = pd.DataFrame(
        {
            "id": ["1", "smi:x"],
            "time": [0.0, 1.0],
            "latitude": [35.0, 35.1],
            "longitude": [-117.0, -117.1],
            "depth": [5.0, 6.0],
        }
    )
    picks = pd.DataFrame(
        {
            "event_id": ["1"],
            "station": ["A"],
            "time": [1.0],
            "weight": [1.0],
            "phase": ["P"],
        }
    )
    dt = pd.DataFrame(
        {
            "id_1": ["1"],
            "id_2": ["007"],
            "station": ["A"],
            "dt": [0.1],
            "weight": [1.0],
            "phase": ["P"],
        }
    )
    match = r"id: event id 'smi:x' is not an integer; .*number_events"
    with pytest.raises(ValueError, match=match):
        hio.write_events(tmp_path / "event.dat", events)
    with pytest.raises(ValueError, match=match):
        hio.write_phase(tmp_path / "phase.dat", events, picks)
    with pytest.raises(ValueError, match="id_2: event id '007'"):
        hio.write_dt_cc(tmp_path / "dt.cc", dt)
    with pytest.raises(ValueError, match="id_2: event id '007'"):
        hio.write_dt_ct(
            tmp_path / "dt.ct", dt.assign(travel_time_1=1.0, travel_time_2=0.9)
        )
    with pytest.raises(ValueError, match="event_id: event id 'x'"):
        hio.write_phase(
            tmp_path / "phase.dat", events.assign(id=[1, 2]), picks.assign(event_id="x")
        )
    with pytest.raises(ValueError, match="ids: event id 'a'"):
        hio.write_res(tmp_path / "hypoDD.res", {}, ["a"], ["A"])
    with pytest.raises(ValueError, match=r"event_ids: event id 1\.9"):
        hio.write_hypodd_inp(
            tmp_path / "hypoDD.inp", {}, [0.0], [5.0], [3.0], data="ct", event_ids=[1.9]
        )
    # decimal text writes as its number
    hio.write_events(tmp_path / "event.dat", events.assign(id=["1", "2"]))
    assert hio.read_events(tmp_path / "event.dat")["id"].tolist() == [1, 2]
