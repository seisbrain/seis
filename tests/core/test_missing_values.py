"""
Columns of tables whose missing values are written in the ways pandas has:
NaN, None and the ``pd.NA`` of its nullable and Arrow types. All mean the same.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import seis.associate.octo as octo
import seis.associate.real as real
import seis.locate.growclust as grow
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
from seis import examples, locate
from seis.core import tables as T
from seis.core._checks import floats
from seis.core._relative import check_differential_times
from seis.core.stations import channel_table

#: Column types that hold a missing number, by name.
NUMBERS = {
    "None": object,
    "Float64": "Float64",
    "Int64": "Int64",
    "arrow float": pd.ArrowDtype(pa.float64()),
    "arrow int": pd.ArrowDtype(pa.int64()),
    "NA": object,
    "arrow nan": pd.ArrowDtype(pa.float64()),
}
FLAGS = NUMBERS | {"boolean": "boolean", "arrow bool": pd.ArrowDtype(pa.bool_())}


def column(values, kind) -> pd.Series:
    """``values`` (None where missing) as a column of the type ``kind``."""
    if kind == "NA":
        values = [pd.NA if v is None else v for v in values]
    if kind == "arrow nan":  # (a NaN that is no null)
        values = pa.array([np.nan if v is None else float(v) for v in values])
    return pd.Series(values, dtype=FLAGS[kind])


@pytest.fixture(scope="module")
def dataset():
    return examples.make_synthetic(n_events=6, seed=3)


@pytest.mark.parametrize("kind", NUMBERS)
def test_floats(kind):
    np.testing.assert_array_equal(floats(column([1, None], kind)), [1.0, np.nan])
    np.testing.assert_array_equal(floats(column([None], kind)), [np.nan])


@pytest.mark.parametrize("kind", FLAGS)
@pytest.mark.parametrize("name", ["origins", "magnitudes", "focal_mechanisms"])
def test_a_missing_flag_is_false(name, kind):
    rows = pd.DataFrame({"event_id": ["a", "a"], "resource_id": ["x", "y"]})
    for flags, want in (([1, None], [True, False]), ([None, None], [False, False])):
        given = rows.assign(preferred=column(flags, kind))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            table = getattr(T.to_tables({name: given}), name)
        assert table["preferred"].tolist() == want


def test_a_missing_flag_as_nan_is_quiet():
    rows = pd.DataFrame({"event_id": ["a", "a"], "mag": [1.0, 2.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tables = T.to_tables({"magnitudes": rows.assign(preferred=[1.0, np.nan])})
    assert tables.magnitudes["preferred"].tolist() == [True, False]


@pytest.mark.parametrize("kind", ["None", "Float64", "arrow float", "NA"])
@pytest.mark.parametrize("program", [hypo, nll])
def test_a_missing_delay_is_none(dataset, program, kind):
    delays = pd.DataFrame({"network": ["XX"], "station": ["S000"], "p_delay": [0.1]})
    catalog = dataset.catalog.select(dataset.catalog.events["event_id"][:1])
    want, got, without = (
        program.locate(catalog, dataset.inventory, dataset.model, delays=d).origins
        for d in (
            delays.assign(s_delay=np.nan),
            delays.assign(s_delay=column([None], kind)),
            None,
        )
    )
    place = ["time", "latitude", "longitude", "depth"]
    pd.testing.assert_frame_equal(got[place], want[place])
    assert not got[place].equals(without[place])  # (the P delay counts)


@pytest.mark.parametrize("kind", ["Float64", "NA"])
def test_growclust_leaves_out_an_event_without_a_depth(dataset, kind):
    dt = locate.catalog_differential_times(dataset.catalog, max_separation=50e3)
    origins = dataset.catalog.origins
    depth = [*origins["depth"][:-1], None]
    with pytest.warns(match=r"^1 event\(s\) without a usable origin"):
        want, got = (
            grow.relocate(
                dataset.catalog.as_dict() | {"origins": origins.assign(depth=d)},
                dataset.inventory,
                dataset.model,
                differential_times=dt,
                fill_cc=1.0,
            ).origins
            for d in (np.array(depth, dtype=float), column(depth, kind))
        )
    place = ["event_id", "preferred", "time", "latitude", "longitude", "depth"]
    pd.testing.assert_frame_equal(got[place], want[place])


@pytest.fixture(scope="module")
def pick_table(dataset):
    """The picks as `associate_tables` takes them, and its two models' stations:
    Octo's in a local frame, REAL's in degrees."""
    channels = channel_table(dataset.inventory).drop_duplicates("station")
    ids = channels["station"].tolist()
    x = 1000.0 * np.arange(len(ids))
    local = pd.DataFrame({"id": ids, "x": x, "y": 0.5 * x, "depth": 0.0})
    places = channels[["latitude", "longitude"]].assign(id=ids, elevation=0.0)
    picks = dataset.catalog.picks
    picks = picks[["station", "time"]].assign(phase=picks["phase_hint"])
    return picks, local.assign(p_delay=0.0), places.reset_index(drop=True)


def associate(program, picks, stations):
    """The events and assignments, and the messages of the warnings."""
    limits = {"xlim": (-2e4, 4e4), "ylim": (-2e4, 4e4), "depth_range": (0.0, 2e4)}
    kw = {"time_before": 30.0, **limits} if program is octo else {"search_radius": 4e4}
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        out = program.associate_tables(picks, stations, (6000.0, 3464.0), **kw)
    return *out, [str(w.message) for w in told]


@pytest.mark.parametrize("kind", ["Float64", "NA", "arrow nan"])
@pytest.mark.parametrize("program, name", [(octo, "p_delay"), (real, "elevation")])
def test_associators_take_a_station_without_a_value(pick_table, program, name, kind):
    """No delay, and sea level with its warning, as for NaN."""
    picks, local, places = pick_table
    stations = local if program is octo else places
    values = [None, *stations[name][1:]]
    results = [
        associate(program, picks, stations.assign(**{name: given}))
        for given in (np.array(values, dtype=float), column(values, kind))
    ]
    (*want, told), (*got, told_too) = results
    assert len(want[1]) and told == told_too
    assert program is octo or any("without an elevation" in t for t in told)
    for a, b in zip(want, got, strict=True):
        pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize(
    "program, name",
    [
        (octo, "x"),
        (octo, "y"),
        (octo, "depth"),
        (real, "latitude"),
        (real, "longitude"),
    ],
)
def test_associators_refuse_a_station_without_a_place(pick_table, program, name):
    """With one error, whichever way the value is missing."""
    picks, local, places = pick_table
    stations = local if program is octo else places
    values = [None, *stations[name][1:]]
    said = []
    for given in (np.array(values, dtype=float), column(values, "NA")):
        with pytest.raises(ValueError) as error:
            associate(program, picks, stations.assign(**{name: given}))
        said.append(str(error.value))
    assert said[0] == said[1]


SPANS = {
    "timedelta": pd.to_timedelta(pd.Series(["1ms", None])),
    "objects": pd.Series([pd.Timedelta("1ms"), 1.0], dtype=object),
    "numpy objects": pd.Series([np.timedelta64(1, "ms"), 1.0], dtype=object),
    "arrow": pd.Series([1000, None], dtype=pd.ArrowDtype(pa.duration("us"))),
    "datetime": pd.to_datetime(pd.Series(["2024-01-01", None])),
    "UTC": pd.to_datetime(pd.Series(["2024-01-01", None]), utc=True),
    "arrow times": pd.Series([1000, None], dtype=pd.ArrowDtype(pa.timestamp("us"))),
    "text": pd.Series(["late", "1.5"]),
}


@pytest.mark.parametrize("kind", SPANS)
def test_times_are_no_numbers(kind):
    """Their counts would pass for seconds: 1 ms is 1000 microseconds."""
    with pytest.raises(ValueError, match=r"^delays\.p_delay: must be numbers"):
        floats(SPANS[kind], "delays.p_delay")
    rows = pd.DataFrame({"event_id": ["a", "a"], "mag": SPANS[kind]})
    with pytest.raises(ValueError, match=r"^magnitudes\.mag: must be numbers"):
        T.to_tables({"magnitudes": rows})


def test_time_spans_are_refused_by_name(dataset):
    span = pd.to_timedelta([0.001], unit="s")
    delays = {"network": ["XX"], "station": ["S000"], "p_delay": span, "s_delay": 0.0}
    for program in (hypo, nll):
        with pytest.raises(ValueError, match=r"delays\.p_delay: must be numbers"):
            program.locate(
                dataset.catalog,
                dataset.inventory,
                dataset.model,
                delays=pd.DataFrame(delays),
            )
    dt = locate.catalog_differential_times(dataset.catalog, max_separation=50e3)
    dt["dt"] = pd.to_timedelta(dt["dt"], unit="s")
    with pytest.raises(ValueError, match=r"differential times\.dt: must be numbers"):
        check_differential_times(dt)


def test_floats_are_not_copied():
    values = np.arange(3.0)
    assert np.shares_memory(floats(values), values)
    assert np.shares_memory(floats(pd.Series(values, copy=False)), values)
    assert not floats(values).flags.writeable
