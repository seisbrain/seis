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
from seis.core.stations import channel_table

#: Column types that hold a missing number, by name.
NUMBERS = {
    "None": object,
    "Float64": "Float64",
    "Int64": "Int64",
    "arrow float": pd.ArrowDtype(pa.float64()),
    "arrow int": pd.ArrowDtype(pa.int64()),
    "NA": object,
}
FLAGS = NUMBERS | {"boolean": "boolean", "arrow bool": pd.ArrowDtype(pa.bool_())}


def column(values, kind) -> pd.Series:
    """``values`` (None where missing) as a column of the type ``kind``."""
    if kind == "NA":
        values = [pd.NA if v is None else v for v in values]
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
    events = locate.events_table(dataset.catalog)
    depth = [*events["depth"][:-1], None]
    with pytest.warns(match=r"^1 event\(s\) without a usable origin"):
        want, got = (
            grow.relocate_tables(
                events.assign(depth=d),
                dataset.inventory,
                dataset.model,
                differential_times=dt,
            )
            for d in (np.array(depth, dtype=float), column(depth, kind))
        )
    pd.testing.assert_frame_equal(got, want)


@pytest.mark.parametrize("kind", ["Float64", "NA"])
def test_associators_take_a_station_without_a_value(dataset, kind):
    """Octo's station delay (none) and REAL's elevation (sea level)."""
    channels = channel_table(dataset.inventory).drop_duplicates("station")
    n = len(channels)
    ids = channels["station"].tolist()
    x = 1000.0 * np.arange(n)
    local = pd.DataFrame({"id": ids, "x": x, "y": 0.5 * x, "depth": 0.0})
    places = channels[["latitude", "longitude"]].assign(id=ids)
    picks = dataset.catalog.picks[["station", "time"]].assign(
        phase=dataset.catalog.picks["phase_hint"]
    )
    values = [0.0] * (n - 1) + [None]
    results = []
    for given in (np.array(values, dtype=float), column(values, kind).to_numpy(object)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results.append(
                [
                    *octo.associate_tables(
                        picks,
                        local.assign(p_delay=given),
                        (6000.0, 3464.0),
                        xlim=(-2e4, 4e4),
                        ylim=(-2e4, 4e4),
                        depth_range=(0.0, 2e4),
                        time_before=30.0,
                    ),
                    *real.associate_tables(
                        picks, places.assign(elevation=given), (6000.0, 3464.0)
                    ),
                ]
            )
    assert len(results[0][-1])  # (REAL associates picks)
    for want, got in zip(*results, strict=True):
        pd.testing.assert_frame_equal(got, want)
