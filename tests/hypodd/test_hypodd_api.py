"""The ObsPy-level API of :mod:`seis.locate.hypodd` against synthetic truth."""

from __future__ import annotations

import copy
import inspect
import re
import warnings

import numpy as np
import obspy
import pandas as pd
import pyarrow as pa
import pytest
from hypodd_helpers import PH, SMALL, exact_dataset, relative
from obspy import UTCDateTime
from obspy.core.event import Arrival, Event, Origin, Pick, WaveformStreamID
from shared import Unreadable

import seis.locate.hypodd as hypodd
from seis.core import to_obspy
from seis.core._relative import DT_COLUMNS
from seis.core._relative import catalog_differential_times as core_dt
from seis.core.stations import channel_table, station_table
from seis.core.tables import to_tables
from seis.core.velocity import layered_model, layered_to_grid
from seis.warnings import (
    DifferentialTimeSkippedWarning,
    DuplicatePickWarning,
    DuplicateWarning,
    EventSkippedWarning,
    LocationFailedWarning,
    MissingElevationWarning,
    MissingStationWarning,
    MissingWaveformWarning,
    PickSkippedWarning,
    QualityWarning,
    SeisWarning,
    StationPositionWarning,
    TimeOutOfRangeWarning,
)


@pytest.fixture
def dataset():
    return exact_dataset()


#: Iterations without residual cutoffs (whose MAD-based thresholds are
#: tiny for exact data).
PLAIN = [[10, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 0]]
#: The same with light LSQR damping.
DAMPED = [[10, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 1]]

#: A table of no differential times, for checks of the other parameters.
NO_DT = pd.DataFrame({c: [] for c in DT_COLUMNS})


def dd(function, catalog, stations, model, **kw):
    """``function`` (``hypodd.relocate`` or ``hypodd.relocate_tables``) of
    ``catalog`` with its ph2dt differential times (:data:`PH`) and the
    hypoDD parameters of :data:`SMALL`, updated with ``kw``."""
    dt = hypodd.ph2dt_differential_times(catalog, stations, **PH)
    return function(catalog, stations, model, differential_times=dt, **(SMALL | kw))


def test_relocation_recovers_relative_locations(dataset):
    out = dd(
        hypodd.relocate,
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        iterations=PLAIN,
    )
    h0, z0 = relative(dataset.catalog, dataset.truth)
    h, z = relative(out, dataset.truth)
    # The catalog starts kilometres off; exact picks bring the relative
    # locations to within tens of metres. SVD holds the cluster centroid
    # at the catalog's, 440 m from the true one, which bends the rays and
    # biases the relative locations (LSQR, unconstrained, recovers them to
    # 1 cm below). Measured 48.56 m and 51.46 m; caps 1.3 x.
    assert h0.max() > 1500 and np.abs(z0).max() > 1500
    assert h.max() < 63.2 and np.abs(z).max() < 67, (h, z)
    # The default iterations cut data by their residuals: still a tenfold
    # improvement (measured 34.98 m and 140.13 m; caps 1.3 x).
    default = dd(hypodd.relocate, dataset.catalog, dataset.inventory, dataset.model)
    h, z = relative(default, dataset.truth)
    assert h.max() < 45.5 and np.abs(z).max() < 182.2, (h, z)
    for event, original in zip(out, dataset.catalog, strict=True):
        origin = event.preferred_origin()
        assert str(origin.method_id) == "smi:local/seis/method/hypodd"
        assert origin.depth_type == "from location"
        assert "HypoDD cluster 1;" in origin.comments[0].text
        # SVD (the default for small catalogs) gives errors.
        assert origin.origin_uncertainty.max_horizontal_uncertainty > 0
        assert origin.depth_errors.uncertainty > 0
        assert origin.time_errors.uncertainty > 0
        assert len(event.origins) == len(original.origins) + 1
    # The input catalog is unchanged.
    assert all(len(e.origins) == 1 for e in dataset.catalog)


def test_lsqr_has_no_errors(dataset):
    out = dd(
        hypodd.relocate,
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        solver="lsqr",
    )
    origin = out[0].preferred_origin()
    assert origin.origin_uncertainty is None and origin.depth_errors.uncertainty is None
    with pytest.raises(TypeError, match="lsqr_errors"):
        hypodd.relocate(
            dataset.catalog, dataset.inventory, dataset.model, lsqr_errors=True
        )
    out = dd(
        hypodd.relocate,
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        solver="lsqr",
        iterations=DAMPED,
    )
    # LSQR moves the centroid too, and recovers the relative locations
    # (measured 0.0120 m and 0.0083 m; caps 1.3 x).
    h, z = relative(out, dataset.truth)
    assert h.max() < 0.0156 and np.abs(z).max() < 0.0108, (h, z)


def test_differential_times_match_the_core_table(dataset):
    dt = hypodd.ph2dt_differential_times(
        dataset.catalog,
        dataset.inventory,
        min_links=2,
        min_observations=4,
        max_pair_station_distance=200000.0,
    )
    assert list(dt.columns[: len(DT_COLUMNS)]) == DT_COLUMNS
    assert len(dt) > 1000
    assert set(dt["phase"]) == {"P", "S"}
    np.testing.assert_allclose(dt["dt"], dt["travel_time_1"] - dt["travel_time_2"])
    # Every row is a pair the core helper also forms, with the same time.
    core = core_dt(dataset.catalog, max_separation=100000.0)
    key = ["event_id_1", "event_id_2", "network", "station", "phase"]
    swapped = core.rename(
        columns={"event_id_1": "event_id_2", "event_id_2": "event_id_1"}
    )
    swapped["dt"] = -swapped["dt"]
    both = pd.concat([core, swapped])
    merged = dt.merge(both, on=key, suffixes=("", "_core"))
    assert len(merged) == len(dt)
    # The core helper rounds times to microseconds; obsplus keeps the ns.
    np.testing.assert_allclose(merged["dt"], merged["dt_core"], rtol=0, atol=2e-6)
    # Pick ids point at the picks of the right events and stations.
    picks = {
        str(p.resource_id): (str(e.resource_id), p.waveform_id.station_code)
        for e in dataset.catalog
        for p in e.picks
    }
    for row in dt.head(50).itertuples(index=False):
        assert picks[row.pick_id_1] == (row.event_id_1, row.station)
        assert picks[row.pick_id_2] == (row.event_id_2, row.station)


def test_given_catalog_and_cross_correlation_times(dataset):
    """One table carries both kinds of data, told apart by ``kind``; the
    kinds present are the data hypoDD uses."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    # Exact differential times as cross-correlation data.
    cc = dt[DT_COLUMNS].assign(weight=0.9, kind="cc")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = hypodd.relocate(
            *args,
            differential_times=cc,
            min_obs=4,
            iterations=[[10, 1.0, 0.5, -9, -9, -9, -9, -9, -9, 0]],
        )
        # (The catalog rows have no kind: inferred from cc, NaN, as "ct".)
        b = hypodd.relocate(
            *args,
            differential_times=pd.concat([dt[DT_COLUMNS], cc]),
            min_obs=4,
            iterations=[[10, 1.0, 0.5, -9, -9, 1.0, 0.5, -9, -9, 0]],
        )
    for out in (a, b):
        # SVD, as in test_relocation_recovers_relative_locations.
        h, z = relative(out, dataset.truth)
        assert h.max() < 63.2 and np.abs(z).max() < 67
    assert "0 P and 0 S catalog" in a[0].preferred_origin().comments[0].text
    assert "0 P and 0 S cross" not in b[0].preferred_origin().comments[0].text
    assert "0 P and 0 S catalog" not in b[0].preferred_origin().comments[0].text
    # The differential times are required: HypoDD selects no pairs itself.
    with pytest.raises(TypeError, match="differential_times"):
        hypodd.relocate(*args)
    with pytest.raises(TypeError, match="differential_times: must be a DataFrame"):
        hypodd.relocate_tables(*args, differential_times=dt.to_dict())


def test_explicit_pair_selection_is_the_implicit_one(dataset):
    """The relocation of ``ph2dt_differential_times`` is that of the
    pairs ``relocate`` selected itself before (ph2dt run inside, with
    one distance for both MAXDIST and DIST): the same rows as the pairs
    of ph2dt's arrays from the picks, relocated by ``relocate_arrays``."""
    from seis.locate.hypodd._catalog import catalog_picks, collect

    args = (dataset.catalog, dataset.inventory, dataset.model)
    ph = dict(PH, max_neighbors=4, max_observations=12, min_weight=0.1)
    explicit = hypodd.relocate_tables(
        *args,
        differential_times=hypodd.ph2dt_differential_times(*args[:2], **ph),
        iterations=PLAIN,
        **SMALL,
    )
    inputs = collect(*args[:2])
    cols, _ = catalog_picks(inputs)
    out = hypodd.ph2dt_differential_times_arrays(
        inputs.events, inputs.stations, cols, **ph
    )
    dt = {k: v for k, v in out["dt"].items() if k not in ("pick_1", "pick_2")}
    implicit = hypodd.relocate_arrays(
        inputs.events,
        inputs.stations,
        dataset.model,
        catalog_dt=dt,
        iterations=PLAIN,
        solver="svd",
        **SMALL,
    )["events"]
    assert explicit["relocated"].all()
    for name in ("latitude", "longitude"):
        np.testing.assert_array_equal(explicit[name], implicit[name])
    np.testing.assert_array_equal(explicit["depth"], implicit["depth"])
    assert explicit.attrs["selection"]["ct_read"] == len(dt["event_1"])
    assert explicit.attrs["selection"]["station_distance"] == 0


@pytest.mark.parametrize(
    "function", ["relocate", "relocate_tables", "ph2dt_differential_times"]
)
def test_unknown_keywords_are_errors(dataset, function):
    """Keywords the functions do not take (also those of the original's
    files or of hypoDD alone) are TypeErrors naming them."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    if function == "ph2dt_differential_times":
        args = args[:2]
    for keyword in ("nope", "picks", "reference_uncertainty"):
        with pytest.raises(TypeError, match=f"unexpected keyword argument '{keyword}'"):
            getattr(hypodd, function)(*args, **{keyword: 0.1})


def test_model_datum(dataset):
    """Moving the model, the events and the stations up by 1000 m together
    moves the results by 1000 m."""
    up = layered_model(dataset.model.depth - 1000.0, dataset.model.vp, dataset.model.vs)
    catalog = to_obspy(dataset.catalog)
    for event in catalog:
        event.preferred_origin().depth -= 1000.0
    inventory = station_table(dataset.inventory)
    inventory["elevation"] += 1000.0
    a = dd(hypodd.relocate, dataset.catalog, dataset.inventory, dataset.model)
    b = dd(hypodd.relocate, catalog, inventory, up)
    for x, y in zip(a, b, strict=True):
        ox, oy = x.preferred_origin(), y.preferred_origin()
        assert abs(ox.depth - oy.depth - 1000.0) < 1e-3
        assert abs(ox.latitude - oy.latitude) < 1e-9
        assert abs(ox.time - oy.time) < 1e-6


def test_skipped_events_dropped_data_and_failures(dataset):
    catalog = to_obspy(dataset.catalog)
    catalog.append(Event())  # no origin
    no_depth = Event(
        origins=[Origin(time=UTCDateTime(2024, 1, 1), latitude=40.0, longitude=-120.0)]
    )
    catalog.append(no_depth)
    # An event far away from the others: unlinked.
    far = catalog[0].copy()
    far.resource_id = "smi:local/far"
    far.preferred_origin().latitude += 3.0
    far.preferred_origin_id = far.origins[0].resource_id
    catalog.append(far)
    # A pick at an unknown station.
    catalog[1].picks[0].waveform_id.station_code = "NOPE"
    args = (catalog, dataset.inventory, dataset.model)
    with pytest.warns(SeisWarning) as record:
        dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    messages = {w.category: str(w.message) for w in record}
    assert len(record) == len(messages) == 2
    assert messages[MissingStationWarning].startswith("1 pick(s)")
    assert "XX.NOPE" in messages[MissingStationWarning]
    with pytest.warns(SeisWarning) as record:
        out = hypodd.relocate(*args, differential_times=dt, **SMALL)
    messages = {w.category: str(w.message) for w in record}
    assert len(record) == len(messages) == 2
    skipped = messages[EventSkippedWarning]
    assert skipped.startswith("2 event(s)")
    assert f"{catalog[12].resource_id} (no origin)" in skipped
    assert f"{no_depth.resource_id} (no depth in its origin)" in skipped
    assert "smi:local/far" in messages[LocationFailedWarning]
    # Skipped events stay in the catalog, unchanged; the unlinked one gets
    # a comment.
    assert len(out) == len(catalog)
    assert out[12].origins == [] and out[12].comments == []
    assert len(out[13].origins) == 1 and out[13].comments == []
    assert len(out[-1].origins) == 1
    assert "not relocated" in out[-1].comments[-1].text
    assert all(len(e.origins) == 2 for e in out[:12])
    # The table has a row per input event, in order; the events not
    # relocated keep their input origins.
    with pytest.warns(SeisWarning):
        frame = dd(hypodd.relocate_tables, catalog, dataset.inventory, dataset.model)
    assert list(frame["event_id"]) == [str(e.resource_id) for e in catalog]
    assert frame["relocated"].iloc[:12].all() and not frame["relocated"].iloc[12:].any()
    assert list(frame["status"].iloc[12:14]) == [-1, -1]
    assert list(frame["reason"].iloc[12:14]) == ["no origin", "no depth in its origin"]
    assert frame["latitude"][13] == 40.0 and np.isnan(frame["depth"][13])
    assert frame["time"][13] == pd.Timestamp("2024-01-01")
    row, origin = frame.iloc[14], far.preferred_origin()
    assert row["status"] > 0
    assert row["reason"].startswith(hypodd.STATUS[row["status"]])
    assert (row["latitude"], row["longitude"], row["depth"]) == (
        origin.latitude,
        origin.longitude,
        origin.depth,
    )
    # (obsplus reads times through float seconds: within a microsecond.)
    assert abs(row["time"] - pd.Timestamp(origin.time.datetime)).total_seconds() < 1e-6
    assert np.isnan(row["horizontal_uncertainty"]) and row["cluster"] == -1
    assert (frame["cluster"].iloc[12:14] == -1).all()


def test_an_unusable_time_fails_both_events_in_any_order(dataset):
    """Two times that are NaN, 0-1 and 0-2: all three events fail, whichever
    row comes first, and the others are relocated the same."""
    dt = core_dt(dataset.catalog).assign(kind="cc", cc=0.9)
    ids = dataset.truth["event_id"].tolist()
    rows = [
        dt.index[(dt["event_id_1"] == ids[0]) & (dt["event_id_2"] == ids[k])][0]
        for k in (1, 2)
    ]
    dt.loc[rows, "dt"] = np.nan
    rest = dt.drop(index=rows)
    frames = []
    for first in (rows, rows[::-1]):
        with pytest.warns(LocationFailedWarning, match=r"^3 event\(s\) not relocated"):
            frames.append(
                hypodd.relocate_tables(
                    dataset.catalog,
                    dataset.inventory,
                    dataset.model,
                    differential_times=pd.concat([dt.loc[first], rest]),
                )
            )
    assert frames[0]["status"].tolist() == [4, 4, 4] + [0] * 9
    pd.testing.assert_frame_equal(*frames)


def test_warnings_point_at_the_caller(dataset):
    catalog = to_obspy(dataset.catalog)
    catalog.append(Event())
    with pytest.warns(EventSkippedWarning) as record:
        dd(hypodd.relocate, catalog, dataset.inventory, dataset.model)
    assert {w.filename for w in record} == {__file__}


def test_phase_and_weight_fallbacks(dataset):
    """Picks without a phase hint take their arrival's phase; a pick
    weighs the time_weight of its arrival, else 1, whatever its time
    uncertainty (the shared rule of seis.core._relative)."""
    from obspy.core.event import Arrival, QuantityError

    kw = dict(min_links=2, min_observations=4, max_pair_station_distance=200000.0)
    base = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **kw)
    catalog = to_obspy(dataset.catalog)
    event = catalog[0]
    for pick in event.picks:
        event.preferred_origin().arrivals.append(
            Arrival(pick_id=pick.resource_id, phase=pick.phase_hint)
        )
        pick.phase_hint = None
    pd.testing.assert_frame_equal(
        hypodd.ph2dt_differential_times(catalog, dataset.inventory, **kw), base
    )
    # Without the arrivals, the event has no usable picks.
    event.preferred_origin().arrivals = []
    lost = hypodd.ph2dt_differential_times(catalog, dataset.inventory, **kw)
    event_id = str(event.resource_id)
    assert event_id not in set(lost["event_id_1"]) | set(lost["event_id_2"])
    # Uncertainties do not weigh (they did before the shared rule: 0.5 s
    # gave (0.05 / 0.5)^2).
    catalog = to_obspy(dataset.catalog)
    for pick in catalog[0].picks:
        pick.time_errors = QuantityError(lower_uncertainty=0.4, upper_uncertainty=0.6)
    pd.testing.assert_frame_equal(
        hypodd.ph2dt_differential_times(catalog, dataset.inventory, **kw), base
    )
    # Arrival weights do: a row weighs the mean of its two picks', with 1
    # for a pick without a finite one.
    origin = catalog[0].preferred_origin()
    weights = [0.5, None, 0.25]
    weight = {}
    for k, pick in enumerate(catalog[0].picks):
        w = weights[k % 3]
        origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=w))
        weight[str(pick.resource_id)] = 1.0 if w is None else w
    dt = hypodd.ph2dt_differential_times(catalog, dataset.inventory, **kw)
    expected = [
        (weight.get(a, 1.0) + weight.get(b, 1.0)) / 2
        for a, b in zip(dt["pick_id_1"], dt["pick_id_2"], strict=True)
    ]
    involved = (dt["event_id_1"] == event_id) | (dt["event_id_2"] == event_id)
    assert involved.any() and len(dt) == len(base)
    assert set(np.round(dt["weight"][involved], 6)) == {0.75, 1.0, 0.625}
    np.testing.assert_array_equal(dt["weight"], expected)
    np.testing.assert_array_equal(dt["weight"][~involved], 1.0)


def test_station_level_inventories(dataset):
    """Inventories without channels (an FDSN default) and with them give
    the same stations."""
    inventory = dataset.inventory.copy()
    for network in inventory:
        for station in network:
            station.channels = []
    a = dd(
        hypodd.relocate_tables,
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        iterations=PLAIN,
    )
    b = dd(
        hypodd.relocate_tables,
        dataset.catalog,
        inventory,
        dataset.model,
        iterations=PLAIN,
    )
    assert a["relocated"].all()
    pd.testing.assert_frame_equal(a, b)


def test_picks_left_out_are_named(dataset):
    """Picks without a time, at unknown stations, and second picks of an
    event, station and phase are left out with a warning each; a pick with
    several faults is named once."""
    base = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    catalog = to_obspy(dataset.catalog)
    event, pick = catalog[0], catalog[0].picks[0]
    at = {"network_code": "XX", "station_code": "NOPE"}
    for changes in (
        dict(time=None),
        dict(time=None, waveform_id=WaveformStreamID(**at)),
        dict(waveform_id=WaveformStreamID(**at)),
        dict(time=pick.time + 0.5),
    ):
        event.picks.append(
            Pick(
                **{
                    "time": pick.time,
                    "waveform_id": pick.waveform_id,
                    "phase_hint": "P",
                    **changes,
                }
            )
        )
    ids = [str(p.resource_id) for p in event.picks]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        dt = hypodd.ph2dt_differential_times(catalog, dataset.inventory, **PH)
    pd.testing.assert_frame_equal(dt, base)
    assert [(w.category, str(w.message)) for w in record] == [
        (
            PickSkippedWarning,
            f"2 pick(s) without a time left out: {ids[-4]}, {ids[-3]}",
        ),
        (
            MissingStationWarning,
            "1 pick(s) at stations without coordinates left out: XX.NOPE",
        ),
        (
            DuplicatePickWarning,
            "1 duplicate pick(s) left out (the first P and the first S pick of an "
            f"event at a station are used): {event.resource_id} P XX.S000..HHZ",
        ),
    ]
    assert {w.filename for w in record} == {__file__}


def _moved(dataset, time):
    """The channel table of ``dataset`` with its first station elsewhere
    until ``time``, that epoch listed first, and the table without it."""
    table = channel_table(dataset.inventory)
    first = table["station"] == table["station"][0]
    old = table[first].assign(end_date=time)
    old[["latitude", "elevation"]] += [0.2, 900.0]
    new = table.assign(start_date=table["start_date"].mask(first, time))
    return pd.concat([old, new], ignore_index=True), new


def test_stations_are_read_at_the_time_of_the_data(dataset):
    """A station that moved has the position of the epoch its data are in,
    not of its first; one whose data are in both epochs has that of the
    first datum's, with a warning."""
    times = [e.preferred_origin().time for e in dataset.catalog]
    kw = dict(
        velocity_model=dataset.model, min_obs=4, max_centroid_distance=200000.0
    )

    def run(stations):
        dt = hypodd.ph2dt_differential_times(dataset.catalog, stations, **PH)
        return dt, hypodd.relocate_tables(
            dataset.catalog, stations, differential_times=dt, **kw
        )

    table, new = _moved(dataset, (min(times) - 1).datetime)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got, want = run(table), run(new)
    for a, b in zip(got, want, strict=True):
        pd.testing.assert_frame_equal(a, b)
    # The first event in the old epoch, the others in the new one.
    table, _ = _moved(dataset, (sorted(times)[1] - 1).datetime)
    with pytest.warns(StationPositionWarning, match="1 station.*: XX") as record:
        both = run(table)
    assert len(record) == 2  # (the pairs' stations, and the relocation's)
    old = table[~table.duplicated(["network", "station", "location", "channel"])]
    old = old.assign(end_date=pd.NaT)
    for a, b in zip(both, run(old), strict=True):
        pd.testing.assert_frame_equal(a, b)


def two_sensors(table):
    """Channel table ``table`` with two sensors at every station, more than
    1 m apart: the broadband (HH?) in a vault 1.2 m down, listed first, and
    an accelerometer (HN?) at the surface. With it the table of the first
    sensor only."""
    broadband = table.assign(depth=1.2)
    channel = table["channel"].str.replace("HH", "HN")
    surface = table.assign(channel=channel, depth=0.0)
    return pd.concat([broadband, surface], ignore_index=True), broadband


def _first_sensor_used(run, stations, n=16):
    """The result of ``run(stations)``, whose one warning names ``n``
    stations with data that do not say which sensor they are of."""
    with pytest.warns(StationPositionWarning) as record:
        out = run(stations)
    assert len(record) == 1
    assert re.match(
        rf"{n} station\(s\) have .* data whose codes or time do not say which; "
        r"these data are used at the station's first listed channel with "
        r"coordinates: XX\.S0",
        str(record[0].message),
    )
    return out


@pytest.mark.parametrize("function", ["ph2dt", "relocate", "relocate_tables"])
def test_data_without_channel_codes_are_used(dataset, function):
    """Picks (a phase.dat) and differential times (dt.ct and dt.cc files)
    without location and channel codes, at stations with two sensors: all
    are used, at the first listed, as if there were no other."""
    both, first = two_sensors(channel_table(dataset.inventory))
    tables = to_tables(dataset.catalog)
    bare = tables.replace(picks=tables.picks.assign(location="", channel=""))
    dt = hypodd.ph2dt_differential_times(bare, first, **PH)
    assert len(dt) == 1529 and (dt["channel"] == "").all()

    def run(stations):
        if function == "ph2dt":
            return hypodd.ph2dt_differential_times(bare, stations, **PH)
        return getattr(hypodd, function)(
            tables, stations, dataset.model, differential_times=dt, **SMALL
        )

    out = _first_sensor_used(run, both)
    if function == "relocate":
        one, two = run(first).origins, out.origins
        new = two["method_id"].str.endswith("hypodd")
        assert new.sum() == 12
        columns = ["latitude", "longitude", "depth", "time"]
        pd.testing.assert_frame_equal(two[columns], one[columns])
        return
    pd.testing.assert_frame_equal(out, run(first))
    if function == "relocate_tables":
        assert out["relocated"].all()
        assert out.attrs["selection"]["ct_kept"] == 1529


def test_pairs_of_picks_on_two_sensors_are_used(dataset):
    """catalog_differential_times gives no location and channel where the two
    picks of a pair are on different sensors, and such data are used.
    correlation_differential_times compares records of one sensor only, and
    says which."""
    import seis.waveform as wf

    both, _ = two_sensors(channel_table(dataset.inventory))
    tables = to_tables(dataset.catalog)
    picks = tables.picks
    other = picks["event_id"].isin(tables.events["event_id"][1::2])
    channel = picks["channel"].mask(other, picks["channel"].str.replace("HH", "HN"))
    tables = tables.replace(picks=picks.assign(channel=channel))
    t = np.arange(400) / 100.0 - 2.0
    wavelet = (1 - 2 * (np.pi * 4 * t) ** 2) * np.exp(-((np.pi * 4 * t) ** 2))
    stream = obspy.Stream(
        obspy.Trace(
            wavelet,
            header=dict(
                network=p.network,
                station=p.station,
                channel=p.channel[:2] + c,
                sampling_rate=100.0,
                starttime=UTCDateTime(p.time.value / 1e9) - 2.0,
            ),
        )
        for p in tables.picks.itertuples()
        for c in ("Z" if p.phase_hint == "P" else "NE")
    )
    ct = core_dt(tables)
    with pytest.warns(MissingWaveformWarning, match="are of different instruments"):
        cc = wf.correlation_differential_times(tables, stream)
    assert 0 < (cc["channel"].str[:2] == "HN").sum() < (cc["channel"] != "").sum()
    for dt, n, warned in (
        (ct, 1536, "do not say which"),
        (cc, (ct["channel"] != "").sum(), "the first listed, used"),
    ):
        assert len(dt) == n and (dt["channel"] != "").sum() == len(cc)
        kw = dict(differential_times=dt, min_obs=0) | {
            "max_centroid_distance": SMALL["max_centroid_distance"]
        }
        with pytest.warns(StationPositionWarning, match=warned):
            out = hypodd.relocate_tables(tables, both, dataset.model, **kw)
        selection = out.attrs["selection"]
        assert selection["ct_kept"] + selection["cc_kept"] == n
        assert out["relocated"].all()


def test_a_channel_without_coordinates_at_a_station_with_others(dataset):
    """Picks of a channel listed without coordinates are left out; data
    without channel codes are used at the station's first channel that has
    them."""
    table = channel_table(dataset.inventory)
    here = table["station"] == "S000"
    # (HHZ, the P picks' channel, is listed first)
    lost = here & (table["channel"] == "HHZ")
    stations = table.assign(latitude=table["latitude"].mask(lost))
    with pytest.warns(MissingStationWarning, match="12 pick.*XX.S000") as record:
        dt = hypodd.ph2dt_differential_times(dataset.catalog, stations, **PH)
    assert len(record) == 1
    assert set(dt.loc[dt["station"] == "S000", "phase"]) == {"S"}
    dt = core_dt(dataset.catalog).assign(location="", channel="")
    kw = dict(velocity_model=dataset.model, differential_times=dt, **SMALL)
    got = _first_sensor_used(
        lambda s: hypodd.relocate_tables(dataset.catalog, s, **kw), stations, n=1
    )
    pd.testing.assert_frame_equal(
        got, hypodd.relocate_tables(dataset.catalog, table, **kw)
    )


def test_data_between_the_epochs_of_a_moved_station_are_used(dataset):
    """Picks with full codes at a time that no epoch holds, at a station at
    different places before and after."""
    table = channel_table(dataset.inventory)
    here = table["station"] == "S000"
    times = sorted(e.preferred_origin().time for e in dataset.catalog)
    before = table.assign(
        end_date=table["end_date"].mask(here, (times[4] - 60).datetime)
    )
    after = table[here].assign(start_date=(times[8] - 60).datetime)
    after["latitude"] += 0.002
    stations = pd.concat([before, after], ignore_index=True)
    want = hypodd.ph2dt_differential_times(dataset.catalog, table, **PH)
    with pytest.warns(StationPositionWarning, match="1 station.*do not say which"):
        got = hypodd.ph2dt_differential_times(dataset.catalog, stations, **PH)
    n = (want["station"] == "S000").sum()
    assert n and (got["station"] == "S000").sum() == n


def test_a_station_without_coordinates_is_missing(dataset):
    """A station in the table without a latitude has no coordinates: its
    data are dropped with the warning of a station not in the table."""
    table = channel_table(dataset.inventory)
    first = table["station"] == table["station"][0]
    for stations in (
        table[~first],
        table.assign(latitude=table["latitude"].mask(first)),
    ):
        with pytest.warns(MissingStationWarning, match="24 pick.*XX") as record:
            dt = hypodd.ph2dt_differential_times(dataset.catalog, stations, **PH)
        assert len(record) == 1
        assert table["station"][0] not in set(dt["station"]) and len(dt)


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("column", ["latitude", "longitude"])
def test_data_of_a_station_without_coordinates(dataset, column, value):
    """Differential times at a station without coordinates are left out as
    those of one that is not listed: the same warnings, locations and counts
    of the data read and dropped."""
    table = channel_table(dataset.inventory)
    first = table["station"] == table["station"][0]
    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    dt.loc[dt.index[dt["station"] == table["station"][0]][0], "weight"] = -1.0
    got = []
    for stations in (
        table[~first],
        table.assign(**{column: table[column].mask(first, value)}),
    ):
        with pytest.warns(SeisWarning) as record:
            frame = hypodd.relocate_tables(
                dataset.catalog,
                stations,
                dataset.model,
                differential_times=dt,
                **SMALL,
            )
        got.append((frame, [(w.category, str(w.message)) for w in record]))
    (want, expected), (frame, messages) = got
    pd.testing.assert_frame_equal(frame, want)
    assert frame.attrs["selection"] == want.attrs["selection"]
    assert frame.attrs["selection"]["bad_station"] == 0
    assert messages == expected
    assert [c for c, _ in messages] == [MissingStationWarning]


def test_stations_without_an_elevation_are_at_sea_level(dataset):
    """A station with differential times and no elevation is at sea level,
    which a warning that names it says; one without data needs none."""
    table = channel_table(dataset.inventory)
    first = table["station"] == table["station"][0]
    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    name = f"{table['network'][0]}.{table['station'][0]}"
    lost = table.assign(elevation=table["elevation"].mask(first))

    def relocate(stations, rows):
        return hypodd.relocate_tables(
            dataset.catalog, stations, dataset.model, differential_times=rows, **SMALL
        )

    with pytest.warns(MissingElevationWarning, match=rf"^1 station.*: {name}$"):
        out = relocate(lost, dt)
    sea = table.assign(elevation=table["elevation"].mask(first, 0.0))
    pd.testing.assert_frame_equal(out, relocate(sea, dt))
    others = dt[dt["station"] != table["station"][0]]
    pd.testing.assert_frame_equal(relocate(lost, others), relocate(table, others))


def _relocated_with(monkeypatch, dataset, edit=None):
    """`relocate_tables` of ``dataset``, and the `relocate_arrays` result it
    used, after ``edit`` (in place) when given."""
    from seis.locate.hypodd import core

    results, real = [], core.relocate_arrays

    def spy(*args, **kw):
        results.append(real(*args, **kw))
        if edit is not None:
            edit(results[-1])
        return results[-1]

    monkeypatch.setattr(core, "relocate_arrays", spy)
    frame = dd(
        hypodd.relocate_tables, dataset.catalog, dataset.inventory, dataset.model
    )
    return frame, results[0]


def test_horizontal_ellipse_holds_95_percent(dataset, monkeypatch):
    # HypoDD's east and north errors are 1.96 sigma each; the ellipse with
    # those semi-axes holds 85.4% of a bivariate normal, the one written as
    # 95% must have semi-axes of sqrt(chi2(2).ppf(0.95)) = 2.4477 sigma. An
    # ellipse needs both errors: one unknown makes all its columns NaN.
    from scipy.stats import chi2

    def one_unknown(result):
        result["events"]["x_error"][1] = np.nan

    frame, result = _relocated_with(monkeypatch, dataset, one_unknown)
    ev = result["events"]
    ok = ev["status"] == 0
    ex, ey = ev["x_error"][ok], ev["y_error"][ok]
    scale = np.sqrt(chi2.ppf(0.95, 2)) / 1.96
    moved = frame[frame["relocated"]]
    assert ok.all() and len(moved) == ok.sum()
    for column, axis in (
        ("max_horizontal_uncertainty", np.maximum(ex, ey)),
        ("horizontal_uncertainty", np.maximum(ex, ey)),
        ("min_horizontal_uncertainty", np.minimum(ex, ey)),
    ):
        np.testing.assert_allclose(moved[column], axis * scale, rtol=1e-12)
        assert np.isnan(moved[column].iloc[1])
    assert np.isnan(moved["azimuth_max_horizontal_uncertainty"].iloc[1])
    assert np.isfinite(moved["depth_uncertainty"]).all()
    assert np.isfinite(moved["horizontal_uncertainty"].drop(moved.index[1])).all()


def test_only_failed_clusters_give_their_message(dataset, monkeypatch):
    # The cluster's message is the reason of the events of a cluster that
    # failed numerically (status 9), not of events that left a cluster on
    # their own (issue #35).
    def statuses(result):
        ev, clusters = result["events"], result["clusters"]
        ev["status"][:3] = [9, 10, 8]
        assert (ev["cluster"][:3] == ev["cluster"][0]).all()
        message = clusters["message"].to_pylist()
        message[list(clusters["number"]).index(ev["cluster"][0])] = "boom"
        result["clusters"]["message"] = pa.array(message, pa.large_string())

    with pytest.warns(Warning, match="3 event"):
        frame, _ = _relocated_with(monkeypatch, dataset, statuses)
    assert frame["reason"].iloc[:3].tolist() == [
        "its cluster failed: boom",
        "no linked events left",
        "relocated above the surface",
    ]


def preferred_origins(catalog):
    """The preferred origins of a catalog's tables, one row per event."""
    from seis.core.tables import to_tables

    origins = to_tables(catalog).origins
    return origins[origins["preferred"].to_numpy(dtype=bool)].reset_index(drop=True)


def test_errors_reach_the_catalog(dataset):
    out = dd(hypodd.relocate, dataset.catalog, dataset.inventory, dataset.model)
    frame = dd(
        hypodd.relocate_tables, dataset.catalog, dataset.inventory, dataset.model
    )
    table = preferred_origins(out)
    assert frame["horizontal_uncertainty"].gt(0).all()
    for col, mine in (
        ("horizontal_uncertainty", "horizontal_uncertainty"),
        ("depth_uncertainty", "depth_uncertainty"),
    ):
        np.testing.assert_allclose(table[col], frame[mine])
    origin = out[0].preferred_origin()
    assert origin.origin_uncertainty.confidence_level == 95.0
    assert origin.depth_errors.confidence_level == 95.0
    assert origin.time_errors.confidence_level == 95.0


def test_errors_of_the_catalog_become_standard_deviations(dataset):
    """HypoDD's own errors, at 95 %, are read back as the one sigma they
    are; without a level they are used as given."""
    from seis.locate.hypodd._catalog import collect

    tables = to_tables(dataset.catalog)
    level = np.where(np.arange(len(tables.origins)) == 0, np.nan, 95.0)
    origins = tables.origins.assign(
        horizontal_uncertainty=2447.747,
        confidence_level=level,
        depth_uncertainty=1959.964,
        depth_confidence_level=level,
    )
    events = collect(tables.replace(origins=origins), dataset.inventory).events
    for name, given in (("horizontal_error", 2447.747), ("depth_error", 1959.964)):
        assert events[name][0] == given
        np.testing.assert_allclose(events[name][1:], 1000.0, rtol=1e-6)


def test_solver(dataset):
    """SVD unless LSQR is asked for, and the condition number of each cluster."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    frame = dd(hypodd.relocate_tables, *args)
    assert frame["horizontal_uncertainty"].notna().all()
    same = dd(hypodd.relocate_tables, *args, solver="svd")
    pd.testing.assert_frame_equal(frame, same)
    frame = dd(hypodd.relocate_tables, *args, solver="lsqr")
    assert frame["horizontal_uncertainty"].isna().all()
    # (more damping, a smaller condition number)
    schedule = hypodd.DEFAULTS["iterations"].copy()
    schedule[:, 9] = 10.0
    less = dd(hypodd.relocate_tables, *args, solver="lsqr", iterations=schedule)
    (few,), (many,) = (f.attrs["condition_number"].values() for f in (frame, less))
    assert list(less.attrs["condition_number"]) == [1]
    assert 1.0 < few < many


def test_a_large_cluster_needs_lsqr():
    """More than 200 events in one cluster: the error says what to give."""
    ex = examples.make_synthetic(n_events=201, n_stations=4, seed=1)
    names = [str(e) for e in to_tables(ex.catalog).events["event_id"]]
    dt = pd.DataFrame(
        {
            "event_id_1": names[:-1],
            "event_id_2": names[1:],
            "network": "XX",
            "station": "S000",
            "location": "",
            "channel": "",
            "phase": "P",
            "dt": 0.0,
            "weight": 1.0,
            "kind": "ct",
        }
    )
    args = (ex.catalog, ex.inventory, ex.model)
    kw = dict(differential_times=dt, min_obs=1)
    with pytest.raises(ValueError, match=r'at most 200 events .*solver="lsqr"'):
        hypodd.relocate_tables(*args, **kw)


def test_dt_is_the_data(dataset):
    """Edits to ``dt`` count (and contradict the travel time columns), and
    tables with repeated index labels are read by position."""
    events = to_tables(dataset.catalog)
    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    args = (events, dataset.inventory, dataset.model)

    def relocate(table):
        return hypodd.relocate_tables(
            *args, differential_times=table, iterations=PLAIN, **SMALL
        )

    base = relocate(dt)
    edited = dt.assign(dt=dt["dt"] + 0.05 * (dt["phase"] == "P"))
    with pytest.raises(ValueError, match="dt differs from travel_time_1"):
        relocate(edited)
    times = ["travel_time_1", "travel_time_2"]
    moved = relocate(edited.drop(columns=times))
    assert np.abs(moved["depth"] - base["depth"]).max() > 10.0
    half = len(dt) // 2
    halves = [
        dt.iloc[:half].reset_index(drop=True),
        dt.iloc[half:].reset_index(drop=True),
    ]
    joined = pd.concat(halves)
    assert joined.index.duplicated().any()
    pd.testing.assert_frame_equal(relocate(joined), base)
    pd.testing.assert_frame_equal(relocate(joined.drop(columns=times)), base)
    # A table joined with one without travel times (as that of
    # seis.core._relative): rows without them use dt.
    mixed = pd.concat([halves[0], halves[1].drop(columns=times)])
    pd.testing.assert_frame_equal(relocate(mixed), base)
    # An infinite travel time is checked, not taken as missing.
    infinite = dt.assign(travel_time_1=dt["travel_time_1"].where(dt.index > 0, np.inf))
    with pytest.raises(ValueError, match="dt differs from travel_time_1"):
        relocate(infinite)


def test_a_missing_station_code_is_no_station():
    """A row without a station code matches no station (pandas factorizes
    a missing value as -1, which must not index the last station)."""
    from seis.locate.hypodd._catalog import _station_rows_of

    table = pd.DataFrame({"network": ["XX", "XX", "XX"], "station": ["B", None, "A"]})
    rows = _station_rows_of(table, [("XX", "A"), ("XX", "B")])
    np.testing.assert_array_equal(rows, [1, -1, 0])
    none = _station_rows_of(table.iloc[1:2], [("XX", "A")])
    np.testing.assert_array_equal(none, [-1])


def test_unknown_differential_time_rows_are_dropped(dataset):
    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)[
        DT_COLUMNS
    ]
    bad = pd.concat(
        [
            dt,
            dt.head(3).assign(event_id_1="smi:local/unknown"),
            dt.head(2).assign(station="NOPE"),
            dt.head(1).assign(event_id_2="smi:local/other", station="NOPE"),
            dt.head(4).assign(weight=-0.5, kind="cc"),
        ]
    )
    with pytest.warns(SeisWarning) as record:
        hypodd.relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=bad,
            **SMALL,
        )
    by_kind = {str(w.message).split()[3]: str(w.message) for w in record}
    events, stations, negative = by_kind["of"], by_kind["at"], by_kind["with"]
    assert [w.category for w in record].count(DifferentialTimeSkippedWarning) == 2
    # A row of an unknown event at an unknown station counts once, as of an
    # unknown event.
    assert events.startswith("4 differential time(s) of unknown or left-out")
    assert "smi:local/unknown" in events and "smi:local/other" in events
    assert stations.startswith("2 differential time(s) at stations without")
    assert "XX.NOPE" in stations
    assert negative.startswith("4 differential time(s) with a negative weight")
    (missing,) = [w for w in record if w.category is MissingStationWarning]
    assert str(missing.message) == stations


def test_negative_weights_of_the_core_table_are_named(dataset):
    """Picks flagged by a negative weight: seis.core._relative.
    ph2dt_differential_times weighs their pairs (|w1| + |w2|) / 2, as
    ph2dt does, so its table is used whole and nothing is reported dropped.
    A table that does hold negative weights is not dropped silently either:
    hypoDD does not use them (none below 1e-5, as the original), and a
    DifferentialTimeSkippedWarning names them."""
    from obspy.core.event import Arrival

    catalog = to_obspy(dataset.catalog)
    for event in catalog:
        origin = event.preferred_origin()
        for pick in event.picks:
            origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=-0.5))
    args = (catalog, dataset.inventory, dataset.model)
    ph2dt = dd(hypodd.relocate_tables, *args)
    assert ph2dt["relocated"].all()
    table = core_dt(catalog)
    assert (table["weight"] == 0.5).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DifferentialTimeSkippedWarning)
        frame = hypodd.relocate_tables(*args, differential_times=table, **SMALL)
    assert frame["relocated"].all()
    with pytest.warns(SeisWarning) as record:
        frame = hypodd.relocate_tables(
            *args, differential_times=table.assign(weight=-0.5), **SMALL
        )
    assert not frame["relocated"].any()
    (dropped,) = [w for w in record if w.category is DifferentialTimeSkippedWarning]
    text = str(dropped.message)
    assert text.startswith(f"{len(table)} differential time(s) with a negative weight")
    assert "(|w1| + |w2|) / 2" in text and "abs(weight)" in text


def test_light_table_weights_are_dropped_with_a_warning(dataset):
    """A deliberate difference (PORTING.md, *Light table weights are dropped
    at reading*): seis drops differential times with a negative weight, or
    one above 0 but below 1e-5, when it reads them, and names them in one
    DifferentialTimeSkippedWarning; the original keeps them until its first iteration
    set with a cutoff. Rows of weight 0 are dropped without a warning."""
    catalog = to_obspy(dataset.catalog)
    args = (catalog, dataset.inventory, dataset.model)
    table = core_dt(catalog)
    assert len(table) > 6
    weight = table["weight"].to_numpy().copy()
    weight[:2] = -0.5
    weight[2:5] = 9e-6
    weight[5] = 0.0
    with pytest.warns(SeisWarning) as record:
        frame = hypodd.relocate_tables(
            *args, differential_times=table.assign(weight=weight), **SMALL
        )
    (dropped,) = [w for w in record if w.category is DifferentialTimeSkippedWarning]
    text = str(dropped.message)
    assert text.startswith("2 differential time(s) with a negative weight not used")
    assert "; 3 differential time(s) with a weight above 0 but below 1e-5" in text
    # The same result as without those six rows.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DifferentialTimeSkippedWarning)
        kept = hypodd.relocate_tables(*args, differential_times=table.iloc[6:], **SMALL)
    pd.testing.assert_frame_equal(frame, kept)


def test_empty_and_unusable_catalogs(dataset):
    from obspy import Catalog

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = dd(hypodd.relocate, Catalog(), dataset.inventory, dataset.model)
    assert len(out) == 0
    with pytest.warns(LocationFailedWarning):
        one = dd(hypodd.relocate, dataset.catalog[:1], dataset.inventory, dataset.model)
    assert len(one[0].origins) == 1


def test_parameters_reach_the_relocation(dataset):
    # P only: no S data are used.
    out = dd(
        hypodd.relocate, dataset.catalog, dataset.inventory, dataset.model, phases="P"
    )
    assert "0 S catalog" in out[0].preferred_origin().comments[0].text
    # Custom iterations, centroid start and invalid values.
    its = np.array([[2, -9, -9, -9, -9, 1, 0.5, -9, -9, 0]])
    out = dd(
        hypodd.relocate,
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        iterations=its,
        start="centroid",
    )
    assert all(len(e.origins) == 2 for e in out)
    args = (dataset.catalog, dataset.inventory, dataset.model)
    with pytest.raises(ValueError, match="solver"):
        hypodd.relocate(*args, differential_times=NO_DT, solver="qr")
    with pytest.raises(ValueError, match="iterations"):
        hypodd.relocate(*args, differential_times=NO_DT, iterations=[1, 2, 3])


def test_travel_times():
    model = layered_model([0.0, 5000.0], [5000.0, 8000.0], [3000.0, 4600.0])
    r = hypodd.travel_times(
        model, "P", 0.0, 0.0, 2000.0, [0.0, 3000.0], [0.0, 4000.0], 0.0
    )
    np.testing.assert_allclose(r["time"], [2.0 / 5.0, np.hypot(5.0, 2.0) / 5.0])
    # Derivatives in s/m: straight up, a deeper source is 1 / vp later per m.
    np.testing.assert_allclose(r["dtdz"][0], 1.0 / 5000.0)
    # Straight up: takeoff 180 degrees; the second ray leaves upward to the
    # north-east (azimuth atan2(3, 4)).
    assert r["takeoff"][0] == pytest.approx(180.0)
    assert r["azimuth"][1] == pytest.approx(np.degrees(np.arctan2(3.0, 4.0)))
    assert r["takeoff"][1] > 90.0
    s = hypodd.travel_times(model, ["S", "s"], 0.0, 0.0, 2000.0, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(s["time"], 2.0 / 3.0)
    # A distant receiver gets the head wave along the 5000 m interface.
    far = hypodd.travel_times(model, 0, 0.0, 0.0, 2000.0, 100000.0, 0.0, 0.0)
    assert far["refracted"][0] and far["takeoff"][0] < 90.0
    with pytest.raises(ValueError, match="'P' or 'S'"):
        hypodd.travel_times(model, "X", 0.0, 0.0, 2000.0, 1000.0, 0.0, 0.0)
    old = dict(source_x=0, source_y=0, receiver_x=0, receiver_y=0)
    with pytest.raises(TypeError, match="'source_depth' and 'receiver_depth'"):
        hypodd.travel_times(model, "P", **old, source_z=1.0, receiver_z=0.0)
    with pytest.raises(TypeError, match=r"keyword argument 'z'$"):
        hypodd.travel_times(model, "P", 0.0, 0.0, 2000.0, 1000.0, 0.0, 0.0, z=1)
    with pytest.raises(ValueError, match="phase codes"):
        hypodd.travel_times(model, 2, 0.0, 0.0, 2000.0, 1000.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        hypodd.travel_times(model, 0, np.nan, 0.0, 2000.0, 1000.0, 0.0, 0.0)
    grid = hypodd.travel_times(model, "P", 0.0, 0.0, 2000.0, np.ones((2, 3)), 0.0, 0.0)
    assert grid["time"].shape == (6,)


def test_defaults_and_status_tables():
    assert hypodd.DEFAULTS["ph2dt"]["max_separation"] == 10000.0
    assert hypodd.DEFAULTS["solver"] == "svd"
    sets = hypodd.DEFAULTS["iterations"]
    assert sets.shape == (4, 10) and (sets[:, 0] == 4).all()
    # Catalog times lead in the first two sets, correlation times in the last two.
    lead = sets[:, 5] > sets[:, 1], sets[:, 6] > sets[:, 2]
    assert np.array(lead).tolist() == [[True, True, False, False]] * 2
    assert hypodd.STATUS[0] == "relocated" and len(hypodd.STATUS) == 12
    assert hypodd.STATUS[hypodd.core._CLUSTER_FAILED] == "its cluster failed"
    assert hypodd.STATUS[-1].startswith("skipped")
    assert hypodd.PH2DT_STATUS[0] == "linked" and len(hypodd.PH2DT_STATUS) == 4


def test_tables_in_and_out(dataset):
    """Event tables and station tables replace the Catalog and the
    Inventory; relocate_tables gives the same origins as relocate, and
    relocate of tables the same rows."""
    from seis.core.tables import EventTables, to_tables

    tables = to_tables(dataset.catalog)
    stations = station_table(dataset.inventory)
    dts = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    kw = dict(differential_times=dts, iterations=PLAIN, **SMALL)
    frame = hypodd.relocate_tables(tables, stations, dataset.model, **kw)
    assert tuple(frame.columns) == hypodd.ORIGIN_COLUMNS
    assert list(frame["event_id"]) == list(tables.events["event_id"])
    assert frame["relocated"].all() and (frame["status"] == 0).all()
    assert (frame["reason"] == "").all()
    out = hypodd.relocate(dataset.catalog, dataset.inventory, dataset.model, **kw)
    again = preferred_origins(out)
    for col in ("latitude", "longitude", "depth"):
        np.testing.assert_allclose(again[col], frame[col], rtol=0, atol=1e-6)
    dt = (again["time"] - frame["time"]).dt.total_seconds().abs()
    assert dt.max() < 1e-5
    np.testing.assert_allclose(again["depth_uncertainty"], frame["depth_uncertainty"])
    # The tables output holds the same origins, preferred.
    result = hypodd.relocate(tables, stations, dataset.model, **kw)
    assert isinstance(result, EventTables) and result is not tables
    new = result.origins[result.origins["preferred"].to_numpy(dtype=bool)]
    assert len(new) == len(frame) and len(result.origins) == 2 * len(frame)
    np.testing.assert_array_equal(new["latitude"], frame["latitude"])
    np.testing.assert_array_equal(new["depth"], frame["depth"])
    np.testing.assert_array_equal(new["depth_uncertainty"], frame["depth_uncertainty"])
    # The cluster, its size and the counts, on the origins as in the frame.
    own = ["cluster", "cluster_size", "n_dt_p", "n_dt_s"]
    np.testing.assert_array_equal(new[own].to_numpy(), frame[own].to_numpy())
    assert (frame["cluster_size"] == len(frame)).all()
    assert out[0].preferred_origin().extra.n_dt_p.value == frame["n_dt_p"][0]
    assert len(tables.origins) == len(frame)
    # The same differential times from tables (a mapping of DataFrames) as
    # from the catalog.
    mapping = {k: getattr(tables, k) for k in ("events", "origins", "picks")}
    a = hypodd.ph2dt_differential_times(mapping, stations, **PH)
    pd.testing.assert_frame_equal(a, dts)
    # Events and origins suffice: the picks are not read.
    minimal = {"events": tables.events, "origins": tables.origins}
    given = hypodd.relocate_tables(minimal, stations, dataset.model, **kw)
    pd.testing.assert_frame_equal(given, frame)
    cc = dts[DT_COLUMNS].assign(weight=1.0, kind="cc")
    frame = hypodd.relocate_tables(
        minimal,
        stations,
        dataset.model,
        differential_times=cc,
        min_obs=4,
        iterations=[[4, 1.0, 0.5, -9, -9, -9, -9, -9, -9, 0]],
    )
    assert frame["relocated"].all() and (frame["n_ct_p"] == 0).all()


def test_table_and_type_errors(dataset):
    tables = to_tables(dataset.catalog)
    stations = station_table(dataset.inventory)
    m = dataset.model
    kw = dict(differential_times=NO_DT)
    with pytest.raises(ValueError, match="missing columns"):
        hypodd.relocate_tables(tables, stations.drop(columns="elevation"), m, **kw)
    with pytest.raises(TypeError, match="ObsPy or pydantic Catalog"):
        hypodd.relocate_tables([1], stations, m, **kw)
    with pytest.raises(TypeError):
        hypodd.relocate_tables(tables, [1], m, **kw)
    with pytest.raises(TypeError, match=r"layered_model\(\) makes it"):
        hypodd.relocate_tables(tables, stations, 1, **kw)
    with pytest.raises(TypeError, match=r"layered_model\(\) makes it"):
        hypodd.travel_times(1, "P", 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    with pytest.raises(TypeError, match="inplace"):
        hypodd.relocate(tables, stations, m, inplace=True, **kw)
    with pytest.raises(ValueError, match="missing columns"):
        hypodd.relocate(
            tables, stations, m, differential_times=pd.DataFrame({"event_id_1": []})
        )


@pytest.mark.parametrize(
    ("kw", "error", "match"),
    [
        (dict(solver="qr"), ValueError, "solver"),
        (dict(phases="X"), ValueError, "phases"),
        (dict(iterations=[1, 2, 3]), ValueError, "iterations"),
        (dict(max_centroid_distance=np.nan), ValueError, "DIST: must not be NaN"),
        (dict(max_azimuthal_gap=np.nan), ValueError, "MAXGAP: must not be NaN"),
        (dict(solver="lsqr", iterations=[[1] + [0] * 8 + [-1]]), ValueError, "DAMP"),
        (dict(differential_times=pd.DataFrame()), ValueError, "missing columns"),
        (dict(differential_times=None), TypeError, "must be a DataFrame"),
        (dict(reference_uncertainty=0.1), TypeError, "unexpected keyword"),
        # (The pair selection is ph2dt_differential_times'.)
        (dict(max_separation=1000.0), TypeError, "unexpected keyword"),
        (dict(use_catalog=False), TypeError, "unexpected keyword"),
    ],
)
def test_parameters_are_checked_before_the_catalog_is_read(dataset, kw, error, match):
    """Every parameter error is raised before the catalog is read (the
    sentinel fails on any read of ``.events``)."""
    kw = dict(differential_times=NO_DT) | kw
    with pytest.raises(error, match=match):
        hypodd.relocate(Unreadable(), dataset.inventory, dataset.model, **kw)
    with pytest.raises(error, match=match):
        hypodd.relocate_tables(Unreadable(), dataset.inventory, dataset.model, **kw)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(max_separation=np.nan), "MAXSEP: must not be NaN"),
        (dict(max_pair_station_distance=-1.0), "MAXDIST: must not be negative"),
        (dict(max_pair_station_distance=np.nan), "MAXDIST: must not be NaN"),
    ],
)
def test_pair_selection_is_checked_before_the_catalog_is_read(dataset, kw, match):
    with pytest.raises(ValueError, match=match):
        hypodd.ph2dt_differential_times(Unreadable(), dataset.inventory, **kw)


def _list_lengths(catalog):
    """Lengths of every list of a catalog and its events."""
    out = []
    for obj in [catalog, *catalog.events]:
        out += [len(v) for v in vars(obj).values() if isinstance(v, list)]
    return out


@pytest.mark.parametrize("kind", ["frozen", "obspy", "pydantic"])
def test_unchanged_input_and_shared_objects(dataset, kind):
    """Results share unchanged objects with a frozen or pydantic input (an
    ordinary ObsPy input is frozen first: copied). The input equals a deep
    copy taken before the call."""
    from seis.core._frozen import is_frozen
    from seis.core.tables import to_pydantic

    catalog = dataset.catalog if kind == "frozen" else to_obspy(dataset.catalog)
    if kind == "pydantic":
        catalog = to_pydantic(catalog)
    inputs = list(catalog.events)
    deep = copy.deepcopy(catalog)
    before = [len(e.origins) for e in inputs]
    lengths = _list_lengths(catalog)
    preferred = [str(e.preferred_origin_id) for e in inputs]
    out = dd(hypodd.relocate, catalog, dataset.inventory, dataset.model)
    if kind == "pydantic":
        assert type(out) is type(catalog)
    else:
        assert is_frozen(out)
    # A new catalog of new events with new lists (an unchanged frozen list
    # is shared) ...
    assert out is not catalog and all(
        a is not b
        and a.origins is not b.origins
        and (a.picks is not b.picks) != (kind == "frozen")
        for a, b in zip(out.events, inputs, strict=True)
    )
    assert _list_lengths(catalog) == lengths and catalog == deep
    assert [str(e.preferred_origin_id) for e in inputs] == preferred
    assert all(len(e.origins) == n + 1 for e, n in zip(out.events, before, strict=True))
    assert all(
        str(e.preferred_origin_id) != p
        for e, p in zip(out.events, preferred, strict=True)
    )
    # ... sharing the unchanged objects in them (frozen copies of an
    # ordinary input's).
    pick, origin = out.events[0].picks[0], out.events[0].origins[0]
    if kind == "obspy":
        assert pick == inputs[0].picks[0] and pick is not inputs[0].picks[0]
        assert origin == inputs[0].origins[0]
    else:
        assert pick is inputs[0].picks[0]
        assert origin is inputs[0].origins[0]
    if kind == "pydantic":
        # Adding to the lists of the result leaves the input unchanged.
        for obj in [out, *out.events]:
            for value in vars(obj).values():
                if isinstance(value, list):
                    value.append(None)
    else:
        with pytest.raises(TypeError, match="immutable"):
            out.events[0].picks.append(None)
    assert _list_lengths(catalog) == lengths and catalog == deep


def test_tables_are_unchanged(dataset):
    """Event tables in: new tables out, the input's as they were."""
    tables = to_tables(dataset.catalog)
    frames = copy.deepcopy(tables.as_dict())
    n = len(tables.origins)
    out = dd(hypodd.relocate, tables, dataset.inventory, dataset.model)
    assert out is not tables and len(out.origins) == 2 * n
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])


# Migration onto the shared core (see "Migration onto the shared core" in
# the crate's PORTING.md): each deliberate change, measured against the
# pre-migration code (cf4edaf) on the same catalogs.


def test_repeated_events_are_numbered(dataset):
    """An event that repeats another's id is ``<id>#2`` (before the
    migration: a ValueError 'event ids must be unique')."""
    catalog = to_obspy(dataset.catalog)
    catalog.append(catalog[0].copy())
    first = str(catalog[0].resource_id)
    frame = dd(hypodd.relocate_tables, catalog, dataset.inventory, dataset.model)
    assert list(frame["event_id"])[-1] == f"{first}#2"
    assert frame["status"].iloc[[0, -1]].tolist() != [-1, -1]
    dt = hypodd.ph2dt_differential_times(catalog, dataset.inventory, **PH)
    assert f"{first}#2" in set(dt["event_id_1"]) | set(dt["event_id_2"])


def test_events_and_picks_without_ids(dataset):
    """An event without a resource id gets a content id, and its picks
    without ids are used (before the migration: an AttributeError)."""
    catalog = to_obspy(dataset.catalog)
    catalog[5].resource_id = None
    for pick in catalog[6].picks[:3]:
        pick.resource_id = None
    base = dd(hypodd.relocate_tables, dataset.catalog, dataset.inventory, dataset.model)
    frame = dd(hypodd.relocate_tables, catalog, dataset.inventory, dataset.model)
    assert frame["event_id"][5].startswith("smi:local/seis/tables/event/")
    assert frame["relocated"].all()
    # The same relocation (the content id changes no input).
    for col in ("latitude", "longitude", "depth"):
        np.testing.assert_array_equal(frame[col], base[col])
    out = dd(hypodd.relocate, catalog, dataset.inventory, dataset.model)
    assert len(out[5].origins) == 2


def test_preferred_origin_of_another_event(dataset):
    """A preferred origin id naming another event's origin is not followed:
    the event starts from its own last origin (before the migration obsplus
    resolved the id globally, and the event started from the other's)."""
    catalog = to_obspy(dataset.catalog)
    catalog[3].preferred_origin_id = catalog[4].origins[0].resource_id
    frame = dd(hypodd.relocate_tables, catalog, dataset.inventory, dataset.model)
    base = dd(hypodd.relocate_tables, dataset.catalog, dataset.inventory, dataset.model)
    pd.testing.assert_frame_equal(frame, base)


def test_times_out_of_range(dataset):
    """A pick or origin time beyond datetime64[ns] is left out of the
    tables with a TimeOutOfRangeWarning, and an event whose reference
    origin it was is left out with the shared EventSkippedWarning (before
    the migration obsplus clipped such times to 2262 and the event was
    'not relocated')."""

    catalog = to_obspy(dataset.catalog)
    catalog[1].picks[0].time = UTCDateTime(2300, 1, 1)
    catalog[2].origins[0].time = UTCDateTime(2300, 1, 1)
    with pytest.warns(SeisWarning) as record:
        frame = dd(hypodd.relocate_tables, catalog, dataset.inventory, dataset.model)
    kinds = {type(w.message) for w in record}
    assert TimeOutOfRangeWarning in kinds and EventSkippedWarning in kinds
    assert str(catalog[2].resource_id) not in set(frame["event_id"])
    assert len(frame) == 11 and frame["relocated"].all()
    with pytest.warns(SeisWarning):
        out = dd(hypodd.relocate, catalog, dataset.inventory, dataset.model)
    assert len(out[2].origins) == 1 and out[2].comments == []


def test_repeated_pick_ids_keep_the_first(dataset):
    """A pick repeating a pick id of its event is left out with the shared
    DuplicateWarning (the same selection as before, which kept the first
    per station and phase)."""

    catalog = to_obspy(dataset.catalog)
    catalog[0].picks.append(catalog[0].picks[0].copy())
    catalog[0].picks[-1].time += 0.5
    with pytest.warns(DuplicateWarning):
        dt = hypodd.ph2dt_differential_times(catalog, dataset.inventory, **PH)
    base = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    pd.testing.assert_frame_equal(dt, base)


def test_longitudes_are_read_exactly(dataset):
    """The origins' coordinates reach HypoDD as given (obsplus's table
    changed six of these longitudes by one unit in the last place)."""
    from seis.locate.hypodd._catalog import collect

    inputs = collect(dataset.catalog, dataset.inventory)
    for k, event in enumerate(dataset.catalog):
        origin = event.preferred_origin()
        assert inputs.events["longitude"][k] == origin.longitude
        assert inputs.events["latitude"][k] == origin.latitude


def test_negative_arrival_weights_flag_picks(dataset):
    """A negative time_weight is ph2dt's flag of a pick to use always, with
    its absolute value as the weight."""
    from obspy.core.event import Arrival

    catalog = to_obspy(dataset.catalog)
    origin = catalog[0].preferred_origin()
    for pick in catalog[0].picks:
        origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=-0.5))
    kw = dict(PH, max_observations=2)
    dt = hypodd.ph2dt_differential_times(catalog, dataset.inventory, **kw)
    base = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **kw)
    event_id = str(catalog[0].resource_id)
    involved = (dt["event_id_1"] == event_id) | (dt["event_id_2"] == event_id)
    was = (base["event_id_1"] == event_id) | (base["event_id_2"] == event_id)
    # Flagged picks pass the observation cap of their pairs.
    assert involved.sum() > was.sum()
    np.testing.assert_array_equal(dt["weight"][involved], 0.75)


def test_magnitudes_preferred_else_last(dataset):
    """An event's magnitude (HypoDD's MAG) is its preferred magnitude,
    else its last; NaN without one."""
    from obspy.core.event import Magnitude

    from seis.locate.hypodd._catalog import collect

    catalog = to_obspy(dataset.catalog)
    a, b = Magnitude(mag=2.5), Magnitude(mag=3.0)
    catalog[0].magnitudes = [a, b]
    catalog[0].preferred_magnitude_id = a.resource_id
    catalog[1].magnitudes = [Magnitude(mag=1.0), Magnitude(mag=1.5)]
    inputs = collect(catalog, dataset.inventory)
    mag = inputs.events["magnitude"]
    assert (mag[0], mag[1]) == (2.5, 1.5)
    assert np.isnan(mag[2:]).all()


def test_result_columns_shared_with_growclust(dataset):
    """``depth_uncertainty`` and the all-data counts ``n_dt_p``/``n_dt_s``
    are named as in GrowClust's results; the counts by kind add up, with
    catalog and cross-correlation data."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    cc = dt[DT_COLUMNS].assign(weight=0.8, kind="cc")
    frame = hypodd.relocate_tables(
        *args, differential_times=pd.concat([dt, cc]), **SMALL
    )
    assert "vertical_uncertainty" not in frame.columns
    assert frame["depth_uncertainty"].gt(0).all()
    for phase in ("p", "s"):
        total = frame[f"n_cc_{phase}"] + frame[f"n_ct_{phase}"]
        assert (frame[f"n_dt_{phase}"] == total).all()
        assert frame[f"n_cc_{phase}"].gt(0).all() and frame[f"n_ct_{phase}"].gt(0).all()


def test_pick_uncertainties_raise_no_migration_notice(dataset):
    """Picks with uncertainties weigh by the shared catalog rule, with no
    notice about an earlier rule (nothing was released before it)."""
    from obspy.core.event import QuantityError

    uncertain = to_obspy(dataset.catalog)
    for event in uncertain:
        for pick in event.picks:
            pick.time_errors = QuantityError(uncertainty=0.15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dt = hypodd.ph2dt_differential_times(uncertain, dataset.inventory, **PH)
    assert len(dt) and not hasattr(hypodd, "PickWeightChangeWarning")


def test_picks_are_read_only_where_needed(dataset, monkeypatch):
    """The table relocation reads no picks; the catalog relocation reads
    them only when there are arrivals to carry to the new origins, and an
    object result keeps the catalog's picks. ph2dt reads them."""
    from seis.core import tables as T

    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    tables = T.to_tables(dataset.catalog)
    read = []
    to_tables = T.to_tables

    def recording(obj, **kw):
        read.append(kw.get("read_picks", True))
        return to_tables(obj, **kw)

    monkeypatch.setattr(T, "to_tables", recording)
    kw = dict(differential_times=dt, iterations=PLAIN, **SMALL)
    args = (dataset.inventory, dataset.model)
    hypodd.relocate_tables(dataset.catalog, *args, **kw)
    assert not any(o.arrivals for e in dataset.catalog for o in e.origins)
    out = hypodd.relocate(dataset.catalog, *args, **kw)
    assert read == [False, False]
    assert not any(o.arrivals for e in out for o in e.origins)
    assert [len(e.picks) for e in out] == [len(e.picks) for e in dataset.catalog]
    # With an arrival to carry, a catalog relocation reads the picks.
    cat = to_obspy(dataset.catalog)
    origin = cat[0].preferred_origin()
    origin.arrivals.append(Arrival(pick_id=cat[0].picks[0].resource_id, phase="P"))
    read.clear()
    out = hypodd.relocate(cat, *args, **kw)
    assert read == [True]
    assert [a.pick_id for a in out[0].preferred_origin().arrivals] == [
        cat[0].picks[0].resource_id
    ]
    read.clear()
    out = hypodd.relocate(tables, *args, **kw)
    assert read == [True]
    assert len(out.picks) == len(tables.picks) > 0
    read.clear()
    hypodd.ph2dt_differential_times(dataset.catalog, *args[:1], **PH)
    assert read == [True]


def test_the_kind_column_tells_the_data_apart(dataset):
    """Catalog ("ct") and cross-correlation ("cc") rows share one table;
    where ``kind`` is missing (no column, or a missing value after a
    concat), it is inferred from ``cc``: finite is cross-correlation data."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    assert set(dt["kind"]) == {"ct"}
    cc = dt.assign(cc=0.9, kind="cc")
    both = [[10, 1.0, 0.5, -9, -9, 1.0, 0.5, -9, -9, 0]]
    kw = dict(iterations=both, **SMALL)
    given = hypodd.relocate_tables(*args, differential_times=pd.concat([dt, cc]), **kw)
    assert given["n_cc_p"].gt(0).all() and given["n_ct_p"].gt(0).all()
    inferred = pd.concat([dt.assign(kind=None), cc.drop(columns="kind")])
    pd.testing.assert_frame_equal(
        hypodd.relocate_tables(*args, differential_times=inferred, **kw), given
    )


def test_type_weights_of_minus_nine_are_announced(dataset):
    """A type weight of -9, "data not used" in the user guide, is read as
    -999 (a weight of 999), as hypoDD reads it: a warning says so, for
    the kinds of data given only (-9 for cross-correlation weights in a
    catalog-only run is the guide's idiom and does nothing). Cutoffs of -9
    are none, as documented, and not announced."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeisWarning)
        quiet = dd(hypodd.relocate_tables, *args, iterations=PLAIN)
    assert quiet["relocated"].all()
    minus_nine = [PLAIN[0], [4, -9, -9, -9, -9, -9, 0.5, -9, -9, 0]]
    match = r"set\(s\) 2 give a type weight"
    with pytest.warns(QualityWarning, match=match) as w:
        dd(hypodd.relocate_tables, *args, iterations=minus_nine)
    text = str(w[0].message)
    assert "weigh 999. Give 0" in text
    assert "any cutoff, WRCC, WDCC, WRCT or WDCT, removes data of either" in text
    cc = hypodd.ph2dt_differential_times(
        *args[:2], min_links=2, max_pair_station_distance=200000.0
    )
    with pytest.warns(QualityWarning, match=r"set\(s\) 1 give a type weight"):
        hypodd.relocate_tables(
            *args,
            differential_times=cc.assign(cc=0.9, kind="cc"),
            iterations=PLAIN,
            max_centroid_distance=200000.0,
        )


def test_warnings_and_errors_number_iteration_sets_alike(dataset):
    """The -9 warning (Python) and the errors of the Rust crate and binding
    about the second iteration set all call it set 2: sets are numbered from
    1 wherever a user reads them."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    niter, wtctp, damp = 0, 5, 9

    def second(column, value):
        row = [1, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 0]
        row[column] = value
        return [PLAIN[0], row]

    with pytest.warns(QualityWarning) as w:
        dd(hypodd.relocate_tables, *args, iterations=second(wtctp, -9))
    numbers = [re.search(r"iteration set\(s\) (\d+) give", str(w[0].message))[1]]
    for column, value in ((damp, -1.0), (wtctp, np.nan), (niter, -1)):
        with pytest.raises(ValueError, match=r"iteration set \d+:") as e:
            hypodd.relocate_tables(
                *args,
                differential_times=NO_DT,
                iterations=second(column, value),
                solver="lsqr",
                **SMALL,
            )
        numbers.append(re.search(r"iteration set (\d+):", str(e.value))[1])
    assert numbers == ["2"] * 4


def _doc_sections(function) -> dict[str, str]:
    """The numpydoc sections of ``function``'s docstring by title (the
    summary under ""), as written in the source."""
    lines = inspect.cleandoc(function.__doc__).splitlines()
    sections, title, start = {}, "", 0
    for k in range(1, len(lines)):
        if set(lines[k]) == {"-"} and len(lines[k]) == len(lines[k - 1]):
            sections[title] = "\n".join(lines[start : k - 1]).strip()
            title, start = lines[k - 1], k + 1
    sections[title] = "\n".join(lines[start:]).strip()
    return sections


def _doc_parameters(function) -> dict[str, str]:
    """The entries of the Parameters section by name line."""
    entries, name = {}, None
    for line in _doc_sections(function)["Parameters"].splitlines():
        if line and not line.startswith(" "):
            name = line
            entries[name] = []
        else:
            entries[name].append(line)
    return {k: "\n".join(v).strip() for k, v in entries.items()}


def _doc_names(line: str) -> set[str]:
    """The parameters that a name line describes."""
    return {name.strip() for name in line.split(" : ")[0].split(",")}


#: The entry of a parameter that `relocate()` describes.
REFERENCE = "As in `relocate()`."


def test_relocate_docstrings_share_their_sections():
    """relocate describes the arguments, and relocate_tables, which takes the
    same but for its catalog, refers to it. Both name every parameter of the
    signature."""
    df, obj = _doc_parameters(hypodd.relocate_tables), _doc_parameters(hypodd.relocate)
    # (relocate_tables takes an events table too, as GrowClust's does.)
    for line, text in df.items():
        assert (text == REFERENCE) == (_doc_names(line) != {"catalog"}), line
    assert REFERENCE not in obj.values()
    for function, params in ((hypodd.relocate_tables, df), (hypodd.relocate, obj)):
        names = set().union(*map(_doc_names, params))
        signature = inspect.signature(function).parameters
        assert names == {n for n in signature if n != "removed"}
    a, b = _doc_sections(hypodd.relocate_tables), _doc_sections(hypodd.relocate)
    for title in ("Raises", "Warns", "Notes"):
        assert "`relocate()`" in a[title], title
    sections = ["", "Parameters", "Returns", "Raises", "Warns", "Notes"]
    assert list(a) == sections
    assert list(b) == [*sections, "Examples"]


#: Parameters documented differently where they differ: the tables (dicts
#: of arrays or DataFrames; relocate_tables's catalog may be an events
#: table), and max_pair_station_distance (MAXDIST of ph2dt, MAXDS of
#: hypoDD), solver and iterations, whose defaults or meaning depend on the
#: function.
DIFFERING = {
    "catalog",
    "events",
    "stations",
    "velocity_model",
    "catalog_dt",
    "cross_dt",
    "max_pair_station_distance",
    "solver",
    "iterations",
}


def test_shared_parameters_are_documented_alike():
    """A parameter of several functions has the same entry (type line and
    meaning) in each, or refers to relocate's, unless it is one of
    DIFFERING."""
    functions = (
        hypodd.ph2dt_differential_times_arrays,
        hypodd.ph2dt_differential_times,
        hypodd.relocate_tables,
        hypodd.relocate,
        hypodd.relocate_arrays,
    )
    described = set().union(*map(_doc_names, _doc_parameters(hypodd.relocate)))
    seen: dict[str, tuple[str, str, str]] = {}
    shared = set()
    for function in functions:
        for line, text in _doc_parameters(function).items():
            if text == REFERENCE:
                assert _doc_names(line) <= described
                shared |= _doc_names(line)
                continue
            name = line.split(" : ")[0]
            if name in DIFFERING:
                continue
            if name in seen:
                assert seen[name][1:] == (line, text), (name, seen[name][0])
                shared.add(name)
            else:
                seen[name] = (function.__name__, line, text)
    assert {"min_weight", "max_observations", "phases"} <= shared
    assert "max_centroid_distance" in shared


def test_cluster_status_codes():
    """CLUSTER_STATUS names the clusters' status codes of relocate_arrays,
    as STATUS does the events'."""
    assert hypodd.CLUSTER_STATUS == {
        0: "relocated",
        1: "not selected (cluster)",
        2: "failed (see its message)",
    }


def test_a_cluster_without_relocated_events_failed():
    # Issue #35: the second event relocates above the surface, which leaves
    # the first without data, although every cutoff is off.
    model = layered_model([0.0], [6000.0], [3500.0])
    events = dict(
        id=np.array([1, 2]),
        time=np.array([1e9, 1e9 + 100]),
        latitude=np.array([39.0, 39.0]),
        longitude=np.array([-111.0, -111.0]),
        depth=np.array([500.0, 500.0]),
    )
    stations = dict(
        latitude=np.array([39.01, 39.1, 38.9, 39.0, 39.0]),
        longitude=np.array([-111.0, -111.0, -111.0, -111.1, -110.9]),
        elevation=np.zeros(5),
    )
    obs = dict(
        event_1=np.zeros(5, dtype=int),
        event_2=np.ones(5, dtype=int),
        station=np.arange(5),
        phase=np.zeros(5, dtype=int),
        weight=np.ones(5),
        travel_time_1=np.array([0.6, 2.0, 2.0, 1.5, 1.5]),
        travel_time_2=np.array([0.2, 2.0, 2.0, 1.5, 1.5]),
    )
    r = hypodd.relocate_arrays(
        events,
        stations,
        model,
        catalog_dt=obs,
        solver="svd",
        min_obs=4,
        iterations=[(1, 1, 0.5, -9, -9000, 1, 0.5, -9, -9000, 70)],
    )
    status = [hypodd.STATUS[int(s)] for s in r["events"]["status"]]
    assert status == ["no linked events left", "relocated above the surface"]
    assert [hypodd.CLUSTER_STATUS[int(s)] for s in r["clusters"]["status"]] == [
        "failed (see its message)"
    ]
    assert r["clusters"]["message"].to_pylist() == [
        "none of its 2 events was relocated"
    ]
    assert np.isnan(r["clusters"]["latitude"]).all()


def test_cutoffs_not_partners_when_partners_remain():
    # Event A loses partner B above the surface in set 1; in set 2 the
    # residual cutoff removes all its data with C, which stays in the
    # cluster. The cutoffs removed A, not its partners (PR #51 review).
    model = layered_model([0.0], [6000.0], [3500.0])
    lat0, lon0, m_per_deg = 39.0, -111.0, 111195.0
    xyz = np.array(
        [[0, 0, 3000.0], [0, 0, 300.0], [300, 200, 3000.0], [-200, 300, 3200.0]]
    )
    corners = [[6000, 6000], [-6000, -6000], [6000, -6000], [-6000, 6000]]
    st_xy = np.array(
        [[0, 1110], [0, 11100], [0, -11100], [-8630, 0], [8630, 0], *corners], float
    )
    to_lon = m_per_deg * np.cos(np.radians(lat0))
    events = dict(
        id=np.arange(1, 5),
        time=1e9 + 100.0 * np.arange(4),
        latitude=lat0 + xyz[:, 1] / m_per_deg,
        longitude=lon0 + xyz[:, 0] / to_lon,
        depth=xyz[:, 2],
    )
    stations = dict(
        latitude=lat0 + st_xy[:, 1] / m_per_deg,
        longitude=lon0 + st_xy[:, 0] / to_lon,
        elevation=np.zeros(len(st_xy)),
    )

    def tt(e, s):
        args = (*xyz[e], st_xy[s, 0], st_xy[s, 1], 0.0)
        return float(hypodd.travel_times(model, "P", *args)["time"][0])

    rows = []
    for s in range(len(st_xy)):
        rows.append((0, 1, s, tt(0, s), tt(1, s) - (0.2 if s == 0 else 0.0)))
        rows.append((0, 2, s, tt(0, s) + (0.25 if s % 2 else -0.25), tt(2, s)))
        rows.append((2, 3, s, tt(2, s), tt(3, s)))
    rows = np.array(rows)
    obs = dict(
        event_1=rows[:, 0].astype(int),
        event_2=rows[:, 1].astype(int),
        station=rows[:, 2].astype(int),
        phase=np.zeros(len(rows), dtype=int),
        weight=np.ones(len(rows)),
        travel_time_1=rows[:, 3],
        travel_time_2=rows[:, 4],
    )
    no_cut = (1, 1, 0.5, -9, -9000, 1, 0.5, -9, -9000, 70)
    cut = (1, 1, 0.5, -9, -9000, 1, 0.5, 0.05, -9000, 70)
    r = hypodd.relocate_arrays(
        events,
        stations,
        model,
        catalog_dt=obs,
        solver="svd",
        min_obs=4,
        iterations=[no_cut, cut],
    )
    status = [hypodd.STATUS[int(s)] for s in r["events"]["status"]]
    assert status == [
        "all data removed by the cutoffs or as too light",
        "relocated above the surface",
        "relocated",
        "relocated",
    ]


def test_cluster_status_of_a_relocation(dataset):
    from seis.locate.hypodd._catalog import catalog_picks, collect

    inputs = collect(dataset.catalog, dataset.inventory)
    cols, _ = catalog_picks(inputs)
    out = hypodd.ph2dt_differential_times_arrays(
        inputs.events,
        inputs.stations,
        cols,
        min_links=2,
        max_pair_station_distance=200000.0,
    )
    dt = {k: v for k, v in out["dt"].items() if k not in ("pick_1", "pick_2")}
    args = (inputs.events, inputs.stations, dataset.model)
    r = hypodd.relocate_arrays(*args, catalog_dt=dt, iterations=PLAIN)
    clusters = r["clusters"]
    assert list(clusters["status"]) == [0]
    assert hypodd.CLUSTER_STATUS[0] == "relocated"
    assert clusters["message"].to_pylist() == [""]
    # Two clusters (pairs within each half of the events only), the first
    # selected.
    half = len(inputs.event_ids) // 2
    within = (dt["event_1"] < half) == (dt["event_2"] < half)
    two = {k: v[within] for k, v in dt.items()}
    r = hypodd.relocate_arrays(*args, catalog_dt=two, iterations=PLAIN, cluster=1)
    status = [hypodd.CLUSTER_STATUS[int(c)] for c in r["clusters"]["status"]]
    assert status == ["relocated", "not selected (cluster)"]
    # A selected cluster is relocated as without the selection (the
    # alternative read_inputs gives to CID), the selection counts too.
    every = hypodd.relocate_arrays(*args, catalog_dt=two, iterations=PLAIN)
    for k in (1, 2):
        one = hypodd.relocate_arrays(*args, catalog_dt=two, iterations=PLAIN, cluster=k)
        rows = every["events"]["cluster"] == k
        assert (
            rows.any()
            and (one["events"]["cluster"] == every["events"]["cluster"]).all()
        )
        for name in ("latitude", "longitude", "depth", "time"):
            np.testing.assert_array_equal(
                one["events"][name][rows], every["events"][name][rows]
            )
    assert one["selection"] == every["selection"]


def test_max_distance_signs(dataset):
    """ph2dt keeps no station with a negative MAXDIST (the original does
    the same), so it is a ValueError; hypoDD reads a negative DIST as no
    limit and 0 as no station, as the original does (probed)."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    with pytest.raises(
        ValueError, match=r"MAXDIST: must not be negative .*, got -1 m \(-0.001 km in a"
    ):
        hypodd.ph2dt_differential_times(*args[:2], max_pair_station_distance=-1.0)
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    kw = dict(differential_times=dt, iterations=PLAIN, min_obs=4)
    assert hypodd.relocate_tables(*args, max_centroid_distance=-1.0, **kw)[
        "relocated"
    ].all()
    with pytest.warns(LocationFailedWarning):
        none = hypodd.relocate_tables(*args, max_centroid_distance=0.0, **kw)
    assert not none["relocated"].any()
    # Every observation is dropped by DIST alone, and counted.
    assert none.attrs["selection"]["station_distance"] == len(dt)
    assert none.attrs["selection"]["ct_kept"] == 0


@pytest.mark.parametrize("name", ["relocate", "relocate_tables"])
def test_a_3d_velocity_model_is_refused(dataset, name):
    """HypoDD takes 1D models only and names the alternative."""
    grid = layered_to_grid(
        dataset.model,
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0",
    )
    match = "HypoDD supports 1D velocity models only; .*seis.locate.growclust.relocate"
    with pytest.raises(ValueError, match=match):
        getattr(hypodd, name)(
            dataset.catalog, dataset.inventory, grid, differential_times=NO_DT
        )


def test_origin_time_corrections_are_applied_once(dataset):
    """``origin_time_correction`` on catalog and cross-correlation rows: the
    relocation is that of the times corrected beforehand (DT - OTC; a
    catalog row's first travel time less it), not that of the uncorrected
    ones (before: the column was ignored on the table path)."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    otc = np.where(np.arange(len(dt)) % 3 == 0, 0.01, np.nan)
    cc = dt[DT_COLUMNS].assign(weight=0.8, kind="cc")
    table = pd.concat([dt, cc]).assign(origin_time_correction=np.r_[otc, otc[::-1]])
    fix, fix_cc = np.nan_to_num(otc), np.nan_to_num(otc[::-1])
    corrected = pd.concat(
        [
            dt.assign(dt=dt["dt"] - fix, travel_time_1=dt["travel_time_1"] - fix),
            cc.assign(dt=cc["dt"] - fix_cc),
        ]
    )
    both = [[10, 1.0, 0.5, -9, -9, 1.0, 0.5, -9, -9, 0]]
    kw = dict(iterations=both, **SMALL)
    got = hypodd.relocate_tables(*args, differential_times=table, **kw)
    want = hypodd.relocate_tables(*args, differential_times=corrected, **kw)
    plain = hypodd.relocate_tables(*args, differential_times=pd.concat([dt, cc]), **kw)
    pd.testing.assert_frame_equal(got, want)
    assert not np.allclose(got["depth"], plain["depth"], rtol=0, atol=1e-3)


def test_relocate_tables_takes_an_events_table(dataset):
    """``relocate_tables`` takes the events table GrowClust's takes
    (`seis.locate.events_table()`), with the same result as the catalog
    (before: a TypeError, so one table could not feed both programs)."""
    from seis.locate import events_table

    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    kw = dict(differential_times=dt, iterations=PLAIN, **SMALL)
    args = (dataset.inventory, dataset.model)
    want = hypodd.relocate_tables(dataset.catalog, *args, **kw)
    events = events_table(dataset.catalog)
    got = hypodd.relocate_tables(events, *args, **kw)
    assert got["relocated"].all()
    pd.testing.assert_frame_equal(got, want)
    with pytest.raises(ValueError, match="missing columns"):
        hypodd.relocate_tables(events.drop(columns="depth"), *args, **kw)
    # ph2dt needs picks: an events table is no catalog for it.
    with pytest.raises(TypeError, match="ObsPy or pydantic Catalog"):
        hypodd.ph2dt_differential_times(events, dataset.inventory)


def test_ph2dt_takes_no_velocity_model(dataset):
    """ph2dt's pairs do not depend on the depth datum: depths and station
    elevations moved together give the same table, so
    ``ph2dt_differential_times`` takes no velocity model (before: one whose
    only use was moving every depth to its top, which changed nothing)."""
    args = (dataset.catalog, dataset.inventory)
    frame = hypodd.ph2dt_differential_times(*args, **PH)
    assert len(frame)
    with pytest.raises(TypeError, match="2 positional arguments"):
        hypodd.ph2dt_differential_times(*args, dataset.model, **PH)
    with pytest.raises(TypeError, match="velocity_model"):
        hypodd.ph2dt_differential_times(*args, velocity_model=dataset.model)
    for shift in (1000.0, -3000.0, 50000.0):
        catalog = to_obspy(dataset.catalog)
        for event in catalog:
            event.preferred_origin().depth += shift
        stations = station_table(dataset.inventory)
        stations["elevation"] -= shift
        moved = hypodd.ph2dt_differential_times(catalog, stations, **PH)
        pd.testing.assert_frame_equal(moved, frame)


def test_relocated_origins_carry_the_arrivals(dataset):
    """Relocated origins carry the arrivals of the origin they started from
    (pick, phase, weight; distance and azimuth from the new epicentre; no
    takeoff angle or residual), for objects and tables alike."""
    from shared import check_carried_arrivals

    import seis.locate.hypoinverse as hypo
    from seis.core import tables as T

    located = hypo.locate(dataset.catalog, dataset.inventory, dataset.model)
    out = dd(
        hypodd.relocate, located, dataset.inventory, dataset.model, iterations=PLAIN
    )
    assert check_carried_arrivals(located, out, dataset.inventory) == len(out)
    origin = out[0].preferred_origin()
    assert origin.depth_errors.confidence_level == 95.0
    tables = dd(
        hypodd.relocate,
        T.to_tables(located),
        dataset.inventory,
        dataset.model,
        iterations=PLAIN,
    )
    new = tables.origins[tables.origins["method_id"].str.endswith("/hypodd")]
    carried = tables.arrivals[tables.arrivals["origin_id"].isin(new["resource_id"])]
    assert len(carried) == len(T.to_tables(located).arrivals)
    assert carried["takeoff_angle"].isna().all() and carried["distance"].notna().all()
