"""The ObsPy-level API of :mod:`seis.locate.hypodd` against synthetic truth."""

from __future__ import annotations

import copy
import re
import warnings

import numpy as np
import obspy
import pandas as pd
import pyarrow as pa
import pytest
from hypodd_helpers import (
    PH,
    SMALL,
    assert_same,
    exact_dataset,
    layers,
    relative,
    sets,
    table,
)
from obspy import UTCDateTime
from obspy.core.event import Arrival, Event, Origin, Pick, WaveformStreamID
from seis._seis import hypodd as _hypodd
from shared import Unreadable, as_kind, make_synthetic, station_table

import seis.locate.hypodd as hypodd
from seis import examples
from seis.core import to_catalog
from seis.core._relative import DT_COLUMNS
from seis.core._relative import catalog_differential_times as core_dt
from seis.core.stations import channel_table
from seis.core.tables import to_tables
from seis.core.traveltime import first_arrival
from seis.core.velocity import layered_model, layered_to_grid
from seis.locate.hypodd._catalog import schedule_array
from seis.warnings import (
    AdjustedWarning,
    DataSkippedWarning,
    DuplicatePickWarning,
    EventSkippedWarning,
    LocationFailedWarning,
    MissingStationWarning,
    MissingWaveformWarning,
    PickSkippedWarning,
    SeisWarning,
)


@pytest.fixture
def dataset():
    return exact_dataset()


#: Iterations without residual cutoffs (whose MAD-based thresholds are
#: tiny for exact data).
PLAIN = sets([10, -9, -9, -9, -9, 1.0, 0.5, -9, -9, 0])
#: The same with light LSQR damping.
DAMPED = PLAIN.assign(damping=1)
#: The same with cross-correlation times too.
BOTH = PLAIN.assign(weight_cc_p=1.0, weight_cc_s=0.5)

#: A table of one differential time, for checks of the other parameters.
ONE_DT = pd.DataFrame({c: ["a"] for c in DT_COLUMNS}).assign(
    phase="P", dt=0.0, weight=1.0, cc=np.nan, kind="ct"
)


def relocation(catalog, stations, model, **kw):
    """What HypoDD finds for ``catalog`` with its ph2dt differential times
    (:data:`PH`) and the options of :data:`SMALL`, updated with ``kw``."""
    dt = hypodd.ph2dt_differential_times(catalog, stations, **PH)
    return hypodd.relocate(
        catalog, stations, model, differential_times=dt, **(SMALL | kw)
    )


def dd(*args, **kw):
    """The catalog of `relocation()`."""
    return relocation(*args, **kw).catalog


def test_relocation_recovers_relative_locations(dataset):
    out = dd(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        schedule=PLAIN,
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
    default = dd(dataset.catalog, dataset.inventory, dataset.model)
    h, z = relative(default, dataset.truth)
    assert h.max() < 45.5 and np.abs(z).max() < 182.2, (h, z)
    for event, original in zip(out, dataset.catalog, strict=True):
        origin = event.preferred_origin()
        assert str(origin.method_id) == "smi:local/seis/method/hypodd"
        assert origin.depth_type == "from location"
        assert "HypoDD cluster 1;" in origin.comments[0].text
        assert "; condition number " in origin.comments[0].text
        # SVD (the default for small catalogs) gives errors.
        assert origin.origin_uncertainty.max_horizontal_uncertainty > 0
        assert origin.depth_errors.uncertainty > 0
        assert origin.time_errors.uncertainty > 0
        assert len(event.origins) == len(original.origins) + 1
    # The input catalog is unchanged.
    assert all(len(e.origins) == 1 for e in dataset.catalog)


def test_lsqr_has_no_errors(dataset):
    out = dd(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        solver="lsqr",
    )
    origin = out[0].preferred_origin()
    assert origin.origin_uncertainty is None and origin.depth_errors.uncertainty is None
    out = dd(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        solver="lsqr",
        schedule=DAMPED,
    )
    # LSQR moves the centroid too, and recovers the relative locations
    # (measured 0.0120 m and 0.0083 m; caps 1.3 x).
    h, z = relative(out, dataset.truth)
    assert h.max() < 0.0156 and np.abs(z).max() < 0.0108, (h, z)


def test_differential_times_match_the_core_table(dataset):
    dt = hypodd.ph2dt_differential_times(
        dataset.catalog,
        dataset.inventory,
        **PH,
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
            schedule=sets([10, 1.0, 0.5, -9, -9, -9, -9, -9, -9, 0]),
        ).catalog
        b = hypodd.relocate(
            *args,
            differential_times=pd.concat([dt[DT_COLUMNS], cc]),
            min_obs=4,
            schedule=BOTH,
        ).catalog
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
    with pytest.raises(TypeError, match="must be a DataFrame, got dict"):
        hypodd.relocate(*args, differential_times=dt.to_dict())


@pytest.mark.parametrize("function", ["relocate", "ph2dt_differential_times"])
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
    catalog = to_catalog(dataset.catalog)
    for event in catalog:
        event.preferred_origin().depth -= 1000.0
    inventory = station_table(dataset.inventory)
    inventory["elevation"] += 1000.0
    a = dd(dataset.catalog, dataset.inventory, dataset.model)
    b = dd(catalog, inventory, up)
    for x, y in zip(a, b, strict=True):
        ox, oy = x.preferred_origin(), y.preferred_origin()
        assert abs(ox.depth - oy.depth - 1000.0) < 1e-3
        assert abs(ox.latitude - oy.latitude) < 1e-9
        assert abs(ox.time - oy.time) < 1e-6


def test_skipped_events_dropped_data_and_failures(dataset):
    catalog = to_catalog(dataset.catalog)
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
        out = hypodd.relocate(*args, differential_times=dt, **SMALL).catalog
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
    # The events not relocated keep their input origins.
    frame = table(out)
    assert list(frame["event_id"]) == [str(e.resource_id) for e in catalog]
    assert frame["relocated"].iloc[:12].all() and not frame["relocated"].iloc[12:].any()
    why = frame["comment"].iloc[-1]
    assert why == (
        "HypoDD: not relocated (no time of this event was left after the selection "
        "(max_station_distance=200000 m))"
    ), why
    # One with times that no pair of min_obs has.
    few = dt.iloc[:2].assign(event_id_2="smi:local/far")
    with pytest.warns(LocationFailedWarning):
        out = hypodd.relocate(
            *args, differential_times=pd.concat([dt, few]), **SMALL
        ).catalog
    why = table(out)["comment"].iloc[-1]
    assert why == "HypoDD: not relocated (no pair with min_obs differential times)"


@pytest.mark.parametrize(
    ("column", "value", "rule"),
    [
        ("dt", np.nan, "must be finite, got nan"),
        ("weight", np.inf, "must be finite and not negative, got inf"),
        ("weight", -0.5, "must be finite and not negative, got -0.5"),
    ],
)
def test_wrong_numbers_are_errors(dataset, column, value, rule):
    """A wrong time or weight is named by its row, before the catalog is read."""
    dt = core_dt(dataset.catalog)
    dt.loc[dt.index[5], column] = value
    with pytest.raises(ValueError, match=rf"{column}\[5\]: {rule}"):
        hypodd.relocate(
            Unreadable(), dataset.inventory, dataset.model, differential_times=dt
        )


def test_warnings_point_at_the_caller(dataset):
    catalog = to_catalog(dataset.catalog)
    catalog.append(Event())
    with pytest.warns(EventSkippedWarning) as record:
        dd(catalog, dataset.inventory, dataset.model)
    assert {w.filename for w in record} == {__file__}


def test_phase_and_weight_fallbacks(dataset):
    """Picks without a phase hint take their arrival's phase; a pick
    weighs the time_weight of its arrival, else 1, whatever its time
    uncertainty (the shared rule of seis.core._relative)."""
    from obspy.core.event import Arrival, QuantityError

    kw = PH
    base = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **kw)
    catalog = to_catalog(dataset.catalog)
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
    catalog = to_catalog(dataset.catalog)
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
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        schedule=PLAIN,
    )
    b = dd(
        dataset.catalog,
        inventory,
        dataset.model,
        schedule=PLAIN,
    )
    assert table(a)["relocated"].all()
    assert_same(a, b)


def test_picks_left_out_are_named(dataset):
    """Picks without a time, at unknown stations, and second picks of an
    event, station and phase are left out with a warning each; a pick with
    several faults is named once."""
    base = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    catalog = to_catalog(dataset.catalog)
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


def test_one_position_per_station(dataset):
    """That of its first listed channel, whichever epoch its data are in."""
    channels = channel_table(dataset.inventory)
    first = channels["station"] == channels["station"][0]
    time = min(e.preferred_origin().time for e in dataset.catalog) - 1
    old = channels[first].assign(time_max=time.datetime)
    old[["latitude", "elevation"]] += [0.2, 900.0]
    new = channels.assign(time_min=channels["time_min"].mask(first, time.datetime))
    kw = dict(velocity_model=dataset.model, min_obs=4, max_station_distance=200000.0)

    def run(stations):
        dt = hypodd.ph2dt_differential_times(dataset.catalog, stations, **PH)
        return dt, hypodd.relocate(
            dataset.catalog, stations, differential_times=dt, **kw
        ).catalog

    for listed, place in (([old, new], old), ([new, old], new)):
        alone = pd.concat([place[place["station"] == channels["station"][0]], channels])
        want = run(alone.drop_duplicates(["station", "channel"]))
        with pytest.warns(AdjustedWarning, match="1 station.*: XX") as record:
            both = run(pd.concat(listed, ignore_index=True))
        assert len(record) == 2  # (the pairs' stations, and the relocation's)
        pd.testing.assert_frame_equal(both[0], want[0])
        assert_same(both[1], want[1])


def two_sensors(table):
    """Channel table ``table`` with two sensors at every station, more than
    1 m apart: the broadband (HH?) in a vault 1.2 m down, listed first, and
    an accelerometer (HN?) at the surface. With it the table of the first
    sensor only."""
    broadband = table.assign(depth=1.2)
    channel = table["channel"].str.replace("HH", "HN")
    surface = table.assign(channel=channel, depth=0.0)
    return pd.concat([broadband, surface], ignore_index=True), broadband


def _first_sensor_used(run, stations):
    """The result of ``run(stations)``, whose one warning names 16 stations."""
    with pytest.warns(AdjustedWarning) as record:
        out = run(stations)
    assert len(record) == 1
    assert re.match(
        r"16 station\(s\) with .* one position per station, the first listed, used .*"
        r": XX\.S0",
        str(record[0].message),
    )
    return out


@pytest.mark.parametrize("function", ["ph2dt", "relocate"])
def test_data_without_channel_codes_are_used(dataset, function):
    """Picks (a phase.dat) and differential times (dt.ct and dt.cc files)
    without location and channel codes, at stations with two sensors: all
    are used, at the first listed, as if there were no other."""
    both, first = two_sensors(channel_table(dataset.inventory))
    tables = to_tables(dataset.catalog)
    bare = tables.replace(picks=tables.picks.assign(location="", channel=""))
    dt = hypodd.ph2dt_differential_times(bare, first, **PH)
    assert len(dt) == 1529 and (dt["channel"] == "").all()
    # (its first top at the sensors, so that none is raised to it)
    model = dataset.model.assign(depth=dataset.model["depth"].clip(lower=1.2))

    def run(stations):
        if function == "ph2dt":
            return hypodd.ph2dt_differential_times(bare, stations, **PH)
        return hypodd.relocate(
            tables, stations, model, differential_times=dt, **SMALL
        ).catalog

    out = _first_sensor_used(run, both)
    if function == "ph2dt":
        pd.testing.assert_frame_equal(out, run(first))
    else:
        assert table(out)["relocated"].all()
        assert_same(out, run(first))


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
    with pytest.warns(
        MissingWaveformWarning, match="without records of one instrument"
    ):
        cc = wf.correlation_differential_times(tables, stream)
    assert 0 < (cc["channel"].str[:2] == "HN").sum() < (cc["channel"] != "").sum()
    for dt, n in ((ct, 1536), (cc, (ct["channel"] != "").sum())):
        assert len(dt) == n and (dt["channel"] != "").sum() == len(cc)
        # (a schedule without cutoffs uses every row)
        kw = SMALL | dict(differential_times=dt, min_obs=1, schedule=BOTH)
        with pytest.warns(AdjustedWarning, match="the first listed, used"):
            out = hypodd.relocate(tables, both, dataset.model, **kw).catalog
        frame = table(out)
        assert frame["relocated"].all()
        # (each time is of two events)
        assert frame[["n_dt_p", "n_dt_s"]].to_numpy().sum() == 2 * n


def test_a_channel_without_coordinates_at_a_station_with_others(dataset):
    """It counts as not listed: the station is at its first channel with them."""
    table = channel_table(dataset.inventory)
    # (HHZ, the P picks' channel, is listed first)
    lost = (table["station"] == "S000") & (table["channel"] == "HHZ")
    stations = table.assign(latitude=table["latitude"].mask(lost))
    pd.testing.assert_frame_equal(
        hypodd.ph2dt_differential_times(dataset.catalog, stations, **PH),
        hypodd.ph2dt_differential_times(dataset.catalog, table, **PH),
    )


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
    those of one that is not listed: the same warnings and
    locations."""
    table = channel_table(dataset.inventory)
    first = table["station"] == table["station"][0]
    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    got = []
    for stations in (
        table[~first],
        table.assign(**{column: table[column].mask(first, value)}),
    ):
        with pytest.warns(SeisWarning) as record:
            frame = hypodd.relocate(
                dataset.catalog,
                stations,
                dataset.model,
                differential_times=dt,
                **SMALL,
            ).catalog
        got.append((frame, [(w.category, str(w.message)) for w in record]))
    (want, expected), (frame, messages) = got
    assert_same(frame, want)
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
        return hypodd.relocate(
            dataset.catalog, stations, dataset.model, differential_times=rows, **SMALL
        ).catalog

    with pytest.warns(AdjustedWarning, match=rf"^1 station.*: {name}$"):
        out = relocate(lost, dt)
    sea = table.assign(elevation=table["elevation"].mask(first, 0.0))
    assert_same(out, relocate(sea, dt))
    others = dt[dt["station"] != table["station"][0]]
    assert_same(relocate(lost, others), relocate(table, others))


def test_stations_below_the_model_are_named(dataset):
    """A borehole sensor below the first top of the model is raised to it, which
    a warning says; with the first top at the sensor it stays where it is."""
    channels = channel_table(dataset.inventory)
    first = channels["station"] == channels["station"][0]
    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    deep = channels.assign(depth=channels["depth"].mask(first, 300.0))

    def relocate(stations, rows, top=0.0):
        model = dataset.model.assign(depth=dataset.model["depth"].clip(lower=top))
        return hypodd.relocate(
            dataset.catalog, stations, model, differential_times=rows, **SMALL
        ).catalog

    name = f"{channels['network'][0]}.{channels['station'][0]}"
    says = rf"^1 station.* raised to it, by up to 300 m: write the first top.*: {name}$"
    with pytest.warns(AdjustedWarning, match=says):
        raised = relocate(deep, dt)
    assert_same(raised, relocate(channels, dt))
    with warnings.catch_warnings():
        warnings.simplefilter("error", AdjustedWarning)
        right = relocate(deep, dt, top=300.0)
        relocate(deep, dt[dt["station"] != channels["station"][0]])
    assert not np.array_equal(table(right)["depth"], table(raised)["depth"])


def _relocated_with(monkeypatch, dataset, edit):
    """The `table()` of the relocation of ``dataset`` with ``edit`` applied (in
    place) to the binding's result, and that result."""
    results, real = [], _hypodd.relocate

    def spy(*args, **kw):
        results.append(real(*args, **kw))
        edit(results[-1])
        return results[-1]

    monkeypatch.setattr(_hypodd, "relocate", spy)
    out = dd(dataset.catalog, dataset.inventory, dataset.model)
    return table(out), results[0]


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
        ("min_horizontal_uncertainty", np.minimum(ex, ey)),
    ):
        np.testing.assert_allclose(moved[column], axis * scale, rtol=1e-12)
        assert np.isnan(moved[column].iloc[1])
    assert np.isnan(moved["azimuth_max_horizontal_uncertainty"].iloc[1])
    # Each level goes with its own uncertainty.
    assert np.isnan(moved["confidence_level"].iloc[1])
    assert np.isfinite(moved["depth_uncertainty"]).all()
    assert (moved["depth_confidence_level"] == 95).all()
    assert (moved["time_confidence_level"] == 95).all()
    assert np.isfinite(moved["max_horizontal_uncertainty"].drop(moved.index[1])).all()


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
    assert frame["comment"].iloc[:3].tolist() == [
        "HypoDD: not relocated (its cluster failed: boom)",
        "HypoDD: not relocated (no linked events left)",
        "HypoDD: not relocated (relocated above the surface)",
    ]


def test_errors_reach_the_catalog(dataset):
    out = dd(dataset.catalog, dataset.inventory, dataset.model)
    assert table(out)["max_horizontal_uncertainty"].gt(0).all()
    origin = out[0].preferred_origin()
    assert origin.origin_uncertainty.confidence_level == 95.0
    assert origin.depth_errors.confidence_level == 95.0
    assert origin.time_errors.confidence_level == 95.0


def test_no_uncertainty_without_redundant_data(dataset):
    """Times no more than the unknowns fit exactly, and a last set of weight 0
    uses none: neither says anything about the errors (they were 0)."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    last = pd.concat([PLAIN, PLAIN.assign(weight_ct_p=0.0, weight_ct_s=0.0)])
    pair = to_catalog(dataset.catalog)[:2]
    dt = hypodd.ph2dt_differential_times(pair, dataset.inventory, **PH).head(4)
    exact = hypodd.relocate(
        pair, *args[1:], differential_times=dt, schedule=PLAIN, **SMALL
    ).catalog
    for out in (table(dd(*args, schedule=last)), table(exact)):
        assert out["relocated"].all()
        for name in ("max_horizontal_uncertainty", "depth_uncertainty"):
            assert out[name].isna().all()
        assert out["time_uncertainty"].isna().all()


def test_an_exact_fit_has_no_uncertainty():
    """Two events at one place fit times of 0 with residuals of exactly 0, which
    say nothing about the errors."""
    angle = np.radians(np.arange(8) * 45.0)
    stations = pd.DataFrame(
        dict(
            network="XX",
            station=[f"S{i}" for i in range(8)],
            latitude=40 + 0.2 * np.cos(angle),
            longitude=-120 + 0.25 * np.sin(angle),
            elevation=0.0,
        )
    )
    events = pd.DataFrame(
        dict(event_id=["a", "b"], time=pd.Timestamp("2020-01-01"), depth=8000.0)
    ).assign(latitude=40.0, longitude=-120.0)
    times = pd.DataFrame(
        dict(station=np.tile(stations["station"], 2), phase=np.repeat(["P", "S"], 8))
    ).assign(event_id_1="a", event_id_2="b", network="XX", dt=0.0, weight=1.0)
    out = hypodd.relocate(
        {"events": events},
        stations,
        layered_model([0.0], [6000.0], [3500.0]),
        differential_times=times.assign(kind="ct"),
        schedule=PLAIN,
    ).catalog
    out = table(out)
    assert out["relocated"].all()
    for name in ("max_horizontal_uncertainty", "depth_uncertainty", "time_uncertainty"):
        assert out[name].isna().all()
    for name in ("confidence_level", "depth_confidence_level", "time_confidence_level"):
        assert out[name].isna().all()


def condition_numbers(out) -> set[float]:
    """The condition numbers in the comments of a result's origins."""
    text = table(out)["comment"].str.extract(r"; condition number (\d+)$")[0]
    return set(text.astype(float))


def test_solver(dataset):
    """SVD unless LSQR is asked for, and the condition number of each cluster."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    out = dd(*args)
    assert table(out)["max_horizontal_uncertainty"].notna().all()
    assert_same(out, dd(*args, solver="svd"))
    out = dd(*args, solver="lsqr")
    assert table(out)["max_horizontal_uncertainty"].isna().all()
    # (more damping, a smaller condition number)
    schedule = hypodd.SCHEDULE.assign(damping=10.0)
    less = dd(*args, solver="lsqr", schedule=schedule)
    (few,), (many,) = map(condition_numbers, (out, less))
    assert 1.0 < few < many


def test_a_changed_schedule_is_not_the_default(dataset, monkeypatch):
    """The default stays as it is where ``SCHEDULE`` is changed in place."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    before = dd(*args, solver="lsqr")
    monkeypatch.setitem(hypodd.SCHEDULE, "damping", 10.0)
    assert_same(before, dd(*args, solver="lsqr"))


def test_a_large_cluster_needs_lsqr():
    """More than 200 events in one cluster: the error says what to give."""
    ex = make_synthetic(n_events=201, n_stations=4, seed=1)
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
        hypodd.relocate(*args, **kw)


def test_dt_is_the_data(dataset):
    """Edits to ``dt`` count (and contradict the travel time columns), and
    tables with repeated index labels are read by position."""
    events = to_tables(dataset.catalog)
    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    args = (events, dataset.inventory, dataset.model)

    def relocate(times):
        return hypodd.relocate(
            *args, differential_times=times, schedule=PLAIN, **SMALL
        ).catalog

    base = relocate(dt)
    edited = dt.assign(dt=dt["dt"] + 0.05 * (dt["phase"] == "P"))
    with pytest.raises(ValueError, match="dt differs from travel_time_1"):
        relocate(edited)
    times = ["travel_time_1", "travel_time_2"]
    moved = relocate(edited.drop(columns=times))
    assert np.abs(table(moved)["depth"] - table(base)["depth"]).max() > 10.0
    half = len(dt) // 2
    halves = [
        dt.iloc[:half].reset_index(drop=True),
        dt.iloc[half:].reset_index(drop=True),
    ]
    joined = pd.concat(halves)
    assert joined.index.duplicated().any()
    assert_same(relocate(joined), base)
    assert_same(relocate(joined.drop(columns=times)), base)
    # A table joined with one without travel times (as that of
    # seis.core._relative): rows without them use dt.
    mixed = pd.concat([halves[0], halves[1].drop(columns=times)])
    assert_same(relocate(mixed), base)
    # An infinite travel time is checked, not taken as missing.
    infinite = dt.assign(travel_time_1=dt["travel_time_1"].where(dt.index > 0, np.inf))
    with pytest.raises(ValueError, match="dt differs from travel_time_1"):
        relocate(infinite)


def test_a_missing_station_code_is_no_station():
    """A row without a station code matches no station (pandas factorizes
    a missing value as -1, which must not index the last station)."""
    from seis.locate.hypodd._catalog import _station_rows_of

    rows_ = pd.DataFrame({"network": ["XX", "XX", "XX"], "station": ["B", None, "A"]})
    rows = _station_rows_of(rows_, [("XX", "A"), ("XX", "B")])
    np.testing.assert_array_equal(rows, [1, -1, 0])
    none = _station_rows_of(rows_.iloc[1:2], [("XX", "A")])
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
    events, stations = by_kind["of"], by_kind["at"]
    assert [w.category for w in record].count(DataSkippedWarning) == 1
    # A row of an unknown event at an unknown station counts once, as of an
    # unknown event.
    assert events.startswith("4 differential time(s) of unknown or left-out")
    assert "smi:local/unknown" in events and "smi:local/other" in events
    assert stations.startswith("2 differential time(s) at stations without")
    assert "XX.NOPE" in stations
    (missing,) = [w for w in record if w.category is MissingStationWarning]
    assert str(missing.message) == stations


def test_flagged_picks_weigh_with_their_size(dataset):
    """Picks flagged by a negative weight: seis.core._relative and
    ph2dt_differential_times weigh their pairs (|w1| + |w2|) / 2, as ph2dt does,
    so no table of seis has a negative weight."""
    from obspy.core.event import Arrival

    catalog = to_catalog(dataset.catalog)
    for event in catalog:
        origin = event.preferred_origin()
        for pick in event.picks:
            origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=-0.5))
    args = (catalog, dataset.inventory, dataset.model)
    assert table(dd(*args))["relocated"].all()
    dt = core_dt(catalog)
    assert (dt["weight"] == 0.5).all()
    out = hypodd.relocate(*args, differential_times=dt, **SMALL).catalog
    assert table(out)["relocated"].all()


def test_weights_below_1e_5_are_not_used(dataset):
    """A deliberate difference (PORTING.md, *Light table weights are dropped at
    reading*): the original keeps them until its first iteration set with a cutoff."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = core_dt(dataset.catalog)
    weight = dt["weight"].to_numpy().copy()
    weight[:6] = 9e-6, 9e-6, 9e-6, 0.0, 0.0, 0.0
    light = dt.assign(weight=weight)
    frame = hypodd.relocate(*args, differential_times=light, **SMALL).catalog
    kept = hypodd.relocate(*args, differential_times=dt.iloc[6:], **SMALL).catalog
    assert_same(frame, kept)


def test_a_catalog_without_a_pair_comes_back(dataset):
    """With a table of iterations that has no rows, but the columns of others."""
    args = (dataset.inventory, dataset.model)
    with pytest.warns(LocationFailedWarning, match="the table has no rows"):
        out, none = relocation(dataset.catalog[:1], *args)
    assert out == dataset.catalog[:1]
    some = relocation(dataset.catalog, *args).iterations
    assert len(none) == 0 < len(some)
    pd.testing.assert_series_equal(none.dtypes, some.dtypes)


def test_iterations(dataset):
    """What the iterations did, in m, s and parts of 1: the comments of the
    events have the last one's, and none of cross-correlation without its times."""
    out, table_ = relocation(dataset.catalog, dataset.inventory, dataset.model)
    n = int(hypodd.SCHEDULE["n_iterations"].sum())
    assert table_["iteration"].tolist() == list(range(1, n + 1))
    assert set(table_["cluster"]) == {1} and set(table_["n_air_quakes"]) == {0}
    assert table_[["cc_fraction", "rms_cc"]].isna().all(axis=None)
    assert set(table_["event_fraction"]) == {1.0} and table_["ct_fraction"][0] == 1.0
    assert table_["ct_fraction"].is_monotonic_decreasing
    last = table_.iloc[-1]
    assert condition_numbers(out) == {np.round(last["condition_number"])}
    assert last["rms_ct"] < table_["rms_ct"][0]


def test_the_shifts_are_the_moves_of_the_events(dataset):
    """Of one iteration: the mean sizes of the moves, each unlike the others, and
    the largest of the mean moves, which LSQR does not hold at 0."""
    one = PLAIN.assign(n_iterations=1, damping=1)
    out, table_ = relocation(
        dataset.catalog, dataset.inventory, dataset.model, solver="lsqr", schedule=one
    )
    before, after = map(table, (dataset.catalog, out))
    where = ["latitude", "longitude", "depth"]
    degree = 111195.0  # (m)
    metres = [degree, degree * np.cos(np.radians(40.0)), 1.0]
    change = (after[where] - before[where]).to_numpy() * metres
    sizes = np.abs(change).mean(axis=0)
    shifts = table_.loc[0, ["y_shift", "x_shift", "depth_shift"]].to_numpy(float)
    # (a degree is not quite as long; the three differ by 2 % and more)
    np.testing.assert_allclose(shifts, sizes, rtol=[4e-3, 4e-3, 1e-6])
    seconds = (after["time"] - before["time"]).dt.total_seconds()
    assert table_["time_shift"][0] == pytest.approx(seconds.abs().mean(), rel=1e-5)
    furthest = np.abs(change.mean(axis=0)).max()
    assert table_["centroid_shift"][0] == pytest.approx(furthest, rel=1e-6)


def test_the_warning_says_how_far_the_others_moved():
    """An event that leaves its cluster moves the others: SVD holds the mean
    of all nearly in place. Where none stays, there is nothing to say."""
    ds = make_synthetic(
        n_events=15, n_stations=12, pick_noise=0.1, event_radius=500.0, seed=6
    )
    dt = hypodd.ph2dt_differential_times(ds.catalog, ds.inventory)
    with pytest.warns(LocationFailedWarning) as record:
        out = hypodd.relocate(
            ds.catalog, ds.inventory, ds.model, differential_times=dt
        ).catalog
    (message,) = (str(w.message) for w in record)
    said = re.search(r"cluster 1 moved (\d+) m as a whole.* above the surface", message)
    frame = table(out)
    stayed = frame["relocated"]
    assert stayed.sum() == 14
    before = to_tables(ds.catalog).origins[stayed.to_numpy()]
    metres = dict(latitude=111.2e3, longitude=85.2e3, depth=1.0)
    moved = [
        (frame[c][stayed].to_numpy() - before[c].to_numpy()).mean() * m
        for c, m in metres.items()
    ]
    assert np.linalg.norm(moved) == pytest.approx(float(said[1]), abs=3.0)
    assert float(said[1]) > 100.0
    schedule = PLAIN.loc[[0, 0]].assign(max_residual_ct=[np.inf, 1e-9])
    args = (ds.catalog, ds.inventory, ds.model)
    with pytest.warns(LocationFailedWarning) as record:
        out = hypodd.relocate(*args, differential_times=dt, schedule=schedule).catalog
    assert not table(out)["relocated"].any()
    assert not any("the rest of cluster" in str(w.message) for w in record)


def test_a_schedule_without_a_weight_for_the_times_given(dataset):
    """An error, whatever weight it has for others or in a set of no iterations;
    0 in a set, or for a phase, is not."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = core_dt(dataset.catalog)
    p = dt[dt["phase"] == "P"]
    none = PLAIN.assign(weight_ct_p=0.0, weight_ct_s=0.0)
    idle = PLAIN.assign(n_iterations=0)
    for times, schedule, names in (
        (dt, none.assign(weight_cc_p=1.0), "weight_ct_p, weight_ct_s"),
        (dt, pd.concat([idle, none]), "weight_ct_p, weight_ct_s"),
        (p, PLAIN.assign(weight_ct_p=0.0), "weight_ct_p"),
        (dt.assign(weight=dt["weight"].where(dt["phase"] == "P", 0.0)),
         PLAIN.assign(weight_ct_p=0.0), "weight_ct_p"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=rf"given \({names}\)$"):
            hypodd.relocate(
                *args, differential_times=times, **(SMALL | dict(schedule=schedule))
            )
    for schedule in (pd.concat([PLAIN, none]), PLAIN.assign(weight_ct_s=0.0)):
        options = SMALL | dict(schedule=schedule)
        out = hypodd.relocate(*args, differential_times=dt, **options).catalog
        assert table(out)["relocated"].all()


def test_no_time_is_left_after_a_selection(dataset):
    """The reason says no more than that: here every pair has too large a gap."""
    with pytest.warns(LocationFailedWarning, match="was left after the selection"):
        out = dd(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            settings={"maxgap": 1.0},
        )
    assert not table(out)["relocated"].any()


def test_parameters_reach_the_relocation(dataset):
    # A schedule, centroid start and invalid values.
    its = PLAIN.assign(n_iterations=2)
    out = dd(
        dataset.catalog,
        dataset.inventory,
        dataset.model,
        schedule=its,
        start_from="centroid",
    )
    assert all(len(e.origins) == 2 for e in out)
    args = (dataset.catalog, dataset.inventory, dataset.model)
    with pytest.raises(ValueError, match="solver"):
        hypodd.relocate(*args, differential_times=ONE_DT, solver="qr")


def test_tables_in_and_out(dataset):
    """Event tables give what the catalog gives, and the result reads back."""
    from seis.core.tables import EventTables

    tables = to_tables(dataset.catalog)
    stations = station_table(dataset.inventory)
    dts = hypodd.ph2dt_differential_times(dataset.catalog, stations, **PH)
    kw = dict(differential_times=dts, schedule=PLAIN, **SMALL)
    out = hypodd.relocate(dataset.catalog, stations, dataset.model, **kw).catalog
    frame = table(out)
    result = hypodd.relocate(tables, stations, dataset.model, **kw).catalog
    assert isinstance(result, EventTables) and result is not tables
    assert_same(result, frame)
    assert len(result.origins) == 2 * len(frame)
    # The cluster, its size and the counts, on the origins.
    assert (frame["cluster"] == 1).all()
    assert (frame["cluster_size"] == len(frame)).all()
    assert out[0].preferred_origin().extra.n_dt_p.value == frame["n_dt_p"][0]
    assert len(tables.origins) == len(frame)
    # The same differential times from tables as from the catalog.
    a = hypodd.ph2dt_differential_times(tables, stations, **PH)
    pd.testing.assert_frame_equal(a, dts)
    # Events and origins suffice: the picks are not read.
    minimal = to_tables({"events": tables.events, "origins": tables.origins})
    assert_same(hypodd.relocate(minimal, stations, dataset.model, **kw).catalog, frame)


def test_table_and_type_errors(dataset):
    tables = to_tables(dataset.catalog)
    stations = station_table(dataset.inventory)
    m = dataset.model
    kw = dict(differential_times=ONE_DT)
    with pytest.raises(ValueError, match="stations: there is no column elevation"):
        hypodd.relocate(tables, stations.drop(columns="elevation"), m, **kw)
    with pytest.raises(TypeError, match="ObsPy or pydantic Catalog"):
        hypodd.relocate([1], stations, m, **kw)
    with pytest.raises(TypeError):
        hypodd.relocate(tables, [1], m, **kw)
    with pytest.raises(TypeError, match=r"layered_model\(\) makes it"):
        hypodd.relocate(tables, stations, 1, **kw)
    for match, dt in (
        ("no column event_id_2, network, st", ONE_DT[["event_id_1"]]),
        ("differential times: .* no column weight", ONE_DT.drop(columns="weight")),
        (r'add \.assign\(kind="ct"\)', ONE_DT.drop(columns="kind")),
    ):
        with pytest.raises(ValueError, match=match):
            hypodd.relocate(tables, stations, m, differential_times=dt)


@pytest.mark.parametrize(
    ("kw", "error", "match"),
    [
        (dict(solver="qr"), ValueError, "solver"),
        (dict(start_from="here"), ValueError, "start_from"),
        (dict(min_obs=0), ValueError, "min_obs: must be at least 1"),
        (dict(max_station_distance=0.0), ValueError, "max_station_distance: must"),
        (dict(schedule=[1, 2, 3]), TypeError, "schedule"),
        (dict(schedule=PLAIN.drop(columns="damping")), ValueError, "damping"),
        (
            dict(schedule=PLAIN.assign(dampin=1)),
            ValueError,
            "takes no column dampin, only",
        ),
        (dict(schedule=PLAIN.assign(max_residual_ct=-9)), ValueError, "set 1: max_res"),
        (dict(schedule=PLAIN.assign(damping=-1), solver="lsqr"), ValueError, "damping"),
        (dict(settings={"maxds": np.nan}), ValueError, "maxds: must"),
        (dict(settings={"maxds": -1.0}), ValueError, "maxds: must be above 0"),
        (dict(settings={"maxgap": 0.0}), ValueError, "maxgap: must be above 0"),
        (dict(differential_times=pd.DataFrame()), ValueError, "no column event_id_1"),
        (dict(differential_times=None), TypeError, "must be a DataFrame"),
        # (The pair selection is ph2dt_differential_times'.)
        (dict(max_separation=1000.0), TypeError, "unexpected keyword"),
        (dict(settings={"maxdist": 1e5}), ValueError, "maxdist"),
    ],
)
def test_parameters_are_checked_before_the_catalog_is_read(dataset, kw, error, match):
    """Every parameter error is raised before the catalog is read (the
    sentinel fails on any read of ``.events``)."""
    kw = dict(differential_times=ONE_DT) | kw
    with pytest.raises(error, match=match):
        hypodd.relocate(Unreadable(), dataset.inventory, dataset.model, **kw)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(max_separation=np.nan), "max_separation: must"),
        (dict(max_neighbors=0), "max_neighbors: must be at least 1"),
        (dict(max_obs=0), "max_obs: must be at least 1"),
        (dict(settings={"maxdist": -1.0}), "maxdist: must be above 0"),
        (dict(settings={"maxdist": np.nan}), "maxdist: must"),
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


@pytest.mark.parametrize("kind", ["obspy", "pydantic"])
def test_unchanged_input(dataset, kind):
    """The input equals a deep copy taken before the call, also after the lists
    of the result are changed. A pydantic result shares the unchanged objects."""
    catalog = as_kind(dataset.catalog, kind)
    inputs = list(catalog.events)
    deep = copy.deepcopy(catalog)
    preferred = [str(e.preferred_origin_id) for e in inputs]
    out = dd(catalog, dataset.inventory, dataset.model)
    assert type(out) is type(catalog) and catalog == deep
    for new, old, before in zip(out.events, inputs, preferred, strict=True):
        assert len(new.origins) == len(old.origins) + 1
        assert str(new.preferred_origin_id) != before
        for name in ("picks", "origins"):
            a, b = getattr(new, name)[0], getattr(old, name)[0]
            assert a == b and (a is b) == (kind == "pydantic")
    lengths = _list_lengths(catalog)
    for obj in [out, *out.events]:
        for value in vars(obj).values():
            if isinstance(value, list):
                value.append(None)
    assert _list_lengths(catalog) == lengths and catalog == deep


def test_tables_are_unchanged(dataset):
    """Event tables in: new tables out, the input's as they were."""
    tables = to_tables(dataset.catalog)
    frames = copy.deepcopy(tables.as_dict())
    n = len(tables.origins)
    out = dd(tables, dataset.inventory, dataset.model)
    assert out is not tables and len(out.origins) == 2 * n
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])


# Migration onto the shared core (see "Migration onto the shared core" in
# the crate's PORTING.md): each deliberate change, measured against the
# pre-migration code (cf4edaf) on the same catalogs.


def test_repeated_events_are_numbered(dataset):
    """An event that repeats another's id is ``<id>#2`` (before the
    migration: a ValueError 'event ids must be unique')."""
    catalog = to_catalog(dataset.catalog)
    catalog.append(catalog[0].copy())
    first = str(catalog[0].resource_id)
    frame = table(dd(catalog, dataset.inventory, dataset.model))
    assert list(frame["event_id"])[-1] == f"{first}#2"
    assert frame["relocated"].iloc[[0, -1]].any()
    dt = hypodd.ph2dt_differential_times(catalog, dataset.inventory, **PH)
    assert f"{first}#2" in set(dt["event_id_1"]) | set(dt["event_id_2"])


def test_events_and_picks_without_ids(dataset):
    """An event without a resource id gets a content id, and its picks
    without ids are used (before the migration: an AttributeError)."""
    catalog = to_catalog(dataset.catalog)
    catalog[5].resource_id = None
    for pick in catalog[6].picks[:3]:
        pick.resource_id = None
    base = table(dd(dataset.catalog, dataset.inventory, dataset.model))
    frame = table(dd(catalog, dataset.inventory, dataset.model))
    assert frame["event_id"][5].startswith("smi:local/seis/tables/event/")
    assert frame["relocated"].all()
    # The same relocation (the content id changes no input).
    for col in ("latitude", "longitude", "depth"):
        np.testing.assert_array_equal(frame[col], base[col])
    out = dd(catalog, dataset.inventory, dataset.model)
    assert len(out[5].origins) == 2


def test_preferred_origin_of_another_event(dataset):
    """A preferred origin id naming another event's origin is not followed:
    the event starts from its own last origin (before the migration obsplus
    resolved the id globally, and the event started from the other's)."""
    catalog = to_catalog(dataset.catalog)
    catalog[3].preferred_origin_id = catalog[4].origins[0].resource_id
    frame = table(dd(catalog, dataset.inventory, dataset.model))
    base = table(dd(dataset.catalog, dataset.inventory, dataset.model))
    assert_same(frame, base)


def test_times_out_of_range(dataset):
    """A time of 2300 counts as missing: the pick is not used, and the event
    whose reference origin has it is not relocated."""

    catalog = to_catalog(dataset.catalog)
    catalog[1].picks[0].time = UTCDateTime(2300, 1, 1)
    catalog[2].origins[0].time = UTCDateTime(2300, 1, 1)
    with pytest.warns(SeisWarning) as record:
        out = dd(catalog, dataset.inventory, dataset.model)
    frame = table(out)
    kinds = {type(w.message) for w in record}
    assert AdjustedWarning in kinds and EventSkippedWarning in kinds
    assert frame.index[~frame["relocated"]].tolist() == [2] and len(frame) == 12
    assert len(out[2].origins) == 1 and out[2].comments == []


def test_repeated_pick_ids_keep_the_first(dataset):
    """A pick repeating a pick id of its event is left out with the shared
    DataSkippedWarning (the same selection as before, which kept the first
    per station and phase)."""

    catalog = to_catalog(dataset.catalog)
    catalog[0].picks.append(catalog[0].picks[0].copy())
    catalog[0].picks[-1].time += 0.5
    with pytest.warns(DataSkippedWarning):
        dt = hypodd.ph2dt_differential_times(catalog, dataset.inventory, **PH)
    base = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    pd.testing.assert_frame_equal(dt, base)


def test_longitudes_are_read_exactly(dataset):
    """The origins' coordinates reach HypoDD as given (obsplus's table
    changed six of these longitudes by one unit in the last place)."""
    from seis.locate.hypodd._catalog import collect

    inputs = collect(to_tables(dataset.catalog), dataset.inventory)
    for k, event in enumerate(dataset.catalog):
        origin = event.preferred_origin()
        assert inputs.events["longitude"][k] == origin.longitude
        assert inputs.events["latitude"][k] == origin.latitude


def test_negative_arrival_weights_flag_picks(dataset):
    """A negative time_weight is ph2dt's flag of a pick to use always, with
    its absolute value as the weight."""
    from obspy.core.event import Arrival

    catalog = to_catalog(dataset.catalog)
    origin = catalog[0].preferred_origin()
    for pick in catalog[0].picks:
        origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=-0.5))
    kw = dict(PH, max_obs=2)
    dt = hypodd.ph2dt_differential_times(catalog, dataset.inventory, **kw)
    base = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **kw)
    event_id = str(catalog[0].resource_id)
    involved = (dt["event_id_1"] == event_id) | (dt["event_id_2"] == event_id)
    was = (base["event_id_1"] == event_id) | (base["event_id_2"] == event_id)
    # Flagged picks pass the observation cap of their pairs.
    assert involved.sum() > was.sum()
    np.testing.assert_array_equal(dt["weight"][involved], 0.75)


def test_counts_add_up(dataset):
    """``n_dt_p`` and ``n_dt_s`` are of both kinds; the comment has them apart."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    cc = dt[DT_COLUMNS].assign(weight=0.8, kind="cc")
    out = hypodd.relocate(
        *args, differential_times=pd.concat([dt, cc]), **SMALL
    ).catalog
    frame = table(out)
    for phase in ("p", "s"):
        total = frame[f"n_cc_{phase}"] + frame[f"n_ct_{phase}"]
        assert (frame[f"n_dt_{phase}"] == total).all()
        assert frame[f"n_cc_{phase}"].gt(0).all() and frame[f"n_ct_{phase}"].gt(0).all()


def test_picks_are_read_only_where_needed(dataset, monkeypatch):
    """The relocation reads the picks only when there are arrivals to carry to
    the new origins, and an object result keeps the catalog's picks. ph2dt reads
    them."""
    from seis.core import tables as T

    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, **PH)
    tables = T.to_tables(dataset.catalog)
    read = []
    to_tables = T.to_tables

    def recording(obj, **kw):
        read.append(kw.get("read_picks", True))
        return to_tables(obj, **kw)

    monkeypatch.setattr(T, "to_tables", recording)
    kw = dict(differential_times=dt, schedule=PLAIN, **SMALL)
    args = (dataset.inventory, dataset.model)
    assert not any(o.arrivals for e in dataset.catalog for o in e.origins)
    out = hypodd.relocate(dataset.catalog, *args, **kw).catalog
    assert read == [False]
    assert not any(o.arrivals for e in out for o in e.origins)
    assert [len(e.picks) for e in out] == [len(e.picks) for e in dataset.catalog]
    # With an arrival to carry, a catalog relocation reads the picks.
    cat = to_catalog(dataset.catalog)
    origin = cat[0].preferred_origin()
    origin.arrivals.append(Arrival(pick_id=cat[0].picks[0].resource_id, phase="P"))
    read.clear()
    out = hypodd.relocate(cat, *args, **kw).catalog
    assert read == [True]
    assert [a.pick_id for a in out[0].preferred_origin().arrivals] == [
        cat[0].picks[0].resource_id
    ]
    out = hypodd.relocate(tables, *args, **kw).catalog
    assert len(out.picks) == len(tables.picks) > 0
    read.clear()
    hypodd.ph2dt_differential_times(dataset.catalog, *args[:1], **PH)
    assert read == [True]


def test_the_kind_column_tells_the_data_apart(dataset):
    """Catalog ("ct") and cross-correlation ("cc") rows share one table;
    ``cc`` does not say which: GrowClust's ``cc`` for catalog times changes
    nothing."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    assert set(dt["kind"]) == {"ct"}
    cc = dt.assign(cc=0.9, kind="cc")
    kw = dict(schedule=BOTH, **SMALL)
    given = hypodd.relocate(*args, differential_times=pd.concat([dt, cc]), **kw).catalog
    counts = table(given)
    assert counts["n_cc_p"].gt(0).all() and counts["n_ct_p"].gt(0).all()
    other = pd.concat([dt.assign(cc=0.0), cc.assign(cc=np.nan)])
    assert_same(hypodd.relocate(*args, differential_times=other, **kw).catalog, given)


def test_weights_of_minus_nine_are_errors(dataset):
    """A weight of -9 for data that are given: "data not used" in the user
    guide, 999 in the program. For data that are not given it does nothing, as in
    the guide's catalog-only example."""
    args = (dataset.catalog, dataset.inventory, dataset.model)
    assert table(dd(*args, schedule=PLAIN))["relocated"].all()
    dt = core_dt(dataset.catalog)
    cc = dt.assign(cc=0.9, kind="cc")
    minus_nine = pd.concat([PLAIN, PLAIN.assign(weight_ct_p=-9)])
    for times, schedule, number in (
        (dt, minus_nine, 2),
        (cc, PLAIN, 1),
        (pd.concat([dt, cc]), PLAIN, 1),
    ):
        match = rf"iteration set {number}: a weight of -9 .* 0 leaves them out"
        with pytest.raises(ValueError, match=match):
            hypodd.relocate(
                Unreadable(), *args[1:], differential_times=times, schedule=schedule
            )


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("damping", -1.0),
        ("weight_ct_p", np.nan),
        ("weight_ct_p", -9.0),
        ("n_iterations", -1),
    ],
)
def test_errors_number_iteration_sets_alike(dataset, column, value):
    """The errors of the Rust crate and binding about the second iteration set
    all call it set 2: sets are numbered from 1 wherever a user reads them."""
    with pytest.raises(ValueError, match=r"iteration set 2:"):
        hypodd.relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=ONE_DT,
            schedule=pd.concat([PLAIN, PLAIN.assign(**{column: value})]),
            solver="lsqr",
        )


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
    no_cut = sets([1, 1, 0.5, -9, -9, 1, 0.5, -9, -9, 70])
    r = _hypodd.relocate(
        events,
        stations,
        *layers(model),
        catalog_dt=obs,
        solver="svd",
        min_obs=4,
        schedule=schedule_array(no_cut),
    )
    status = [_hypodd.EVENT_STATUS[int(s)] for s in r["events"]["status"]]
    assert status == ["no linked events left", "relocated above the surface"]
    assert r["clusters"]["message"].to_pylist() == [
        "none of its 2 events was relocated"
    ]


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
        distance = np.hypot(*(xyz[e, :2] - st_xy[s]))
        return first_arrival(model, xyz[e, 2], distance, "P")[0]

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
    no_cut = sets([1, 1, 0.5, -9, -9, 1, 0.5, -9, -9, 70])
    cut = no_cut.assign(max_residual_ct=0.05)
    r = _hypodd.relocate(
        events,
        stations,
        *layers(model),
        catalog_dt=obs,
        solver="svd",
        min_obs=4,
        schedule=schedule_array(pd.concat([no_cut, cut])),
    )
    status = [_hypodd.EVENT_STATUS[int(s)] for s in r["events"]["status"]]
    assert status == [
        "fewer than 4 differential times remain",
        "relocated above the surface",
        "relocated",
        "relocated",
    ]


def test_a_3d_velocity_model_is_refused(dataset):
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
        hypodd.relocate(
            dataset.catalog, dataset.inventory, grid, differential_times=ONE_DT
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
    times = pd.concat([dt, cc]).assign(origin_time_correction=np.r_[otc, otc[::-1]])
    fix, fix_cc = np.nan_to_num(otc), np.nan_to_num(otc[::-1])
    corrected = pd.concat(
        [
            dt.assign(dt=dt["dt"] - fix, travel_time_1=dt["travel_time_1"] - fix),
            cc.assign(dt=cc["dt"] - fix_cc),
        ]
    )
    kw = dict(schedule=BOTH, **SMALL)
    got = hypodd.relocate(*args, differential_times=times, **kw).catalog
    want = hypodd.relocate(*args, differential_times=corrected, **kw).catalog
    plain = hypodd.relocate(*args, differential_times=pd.concat([dt, cc]), **kw).catalog
    assert_same(got, want)
    got, plain = table(got), table(plain)
    assert not np.allclose(got["depth"], plain["depth"], rtol=0, atol=1e-3)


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
        catalog = to_catalog(dataset.catalog)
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

    located = hypo.locate(dataset.catalog, dataset.inventory, dataset.model).catalog
    out = dd(located, dataset.inventory, dataset.model, schedule=PLAIN)
    assert check_carried_arrivals(located, out, dataset.inventory) == len(out)
    origin = out[0].preferred_origin()
    assert origin.depth_errors.confidence_level == 95.0
    tables = dd(
        T.to_tables(located),
        dataset.inventory,
        dataset.model,
        schedule=PLAIN,
    )
    new = tables.origins[tables.origins["method_id"].str.endswith("/hypodd")]
    carried = tables.arrivals[tables.arrivals["origin_id"].isin(new["resource_id"])]
    assert len(carried) == len(T.to_tables(located).arrivals)
    assert carried["takeoff_angle"].isna().all() and carried["distance"].notna().all()


def test_an_event_that_runs_off_is_left_out():
    """Two stations 10 m apart whose times contradict each other by 0.5 s move
    the first event thousands of kilometres; the others are relocated."""
    ex = examples.load()
    first, others = ex.truth["event_id"].iloc[0], len(ex.truth) - 1
    stations = channel_table(ex.inventory)
    twin = stations[stations["station"] == stations["station"].iloc[0]]
    twin = twin.assign(station="TWIN", latitude=twin["latitude"] + 10 / 111e3)
    times = ex.differential_times
    its = (times[["event_id_1", "event_id_2"]] == first).any(axis=1)
    at = (times["station"] == stations["station"].iloc[0]) & (times["phase"] == "P")
    one = times[its & at].iloc[:1]
    with pytest.warns(LocationFailedWarning, match="beyond the range of the local"):
        out = hypodd.relocate(
            ex.catalog,
            pd.concat([stations, twin], ignore_index=True),
            ex.model,
            differential_times=pd.concat(
                [times[~its], one, one.assign(station="TWIN", dt=one["dt"] + 0.5)],
                ignore_index=True,
            ),
            solver="lsqr",
            schedule=hypodd.SCHEDULE.assign(damping=1e-6, max_residual_ct=np.inf),
            min_obs=1,
        ).catalog
    moved = out.origins.query("preferred")["method_id"].str.endswith("/hypodd")
    assert moved.sum() == others


@pytest.mark.parametrize(
    ("n", "weight", "relocated"), [(3, 0.5, False), (4, 0.5, True), (5, 0.0, False)]
)
def test_an_event_needs_four_times(n, weight, relocated):
    """As many as its place and time have unknowns. One is of S: with a weight
    of 0 for S it holds nothing."""
    ex = examples.load()
    first, times = ex.truth["event_id"].iloc[0], ex.differential_times
    its = (times[["event_id_1", "event_id_2"]] == first).any(axis=1)
    p, s = (times[its & (times["phase"] == phase)] for phase in "PS")
    p = p.iloc[:: len(ex.truth)][: 3 if weight == 0 else n - 1]
    few = pd.concat([p, s.iloc[: n - len(p)]])
    assert len(few) == n
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out = hypodd.relocate(
            ex.catalog,
            ex.inventory,
            ex.model,
            differential_times=pd.concat([times[~its], few], ignore_index=True),
            solver="lsqr",
            schedule=hypodd.SCHEDULE.assign(weight_ct_s=weight),
            min_obs=1,
        ).catalog
    origins = out.origins.query("preferred").set_index("event_id")
    assert origins["method_id"][first].endswith("/hypodd") == relocated
    assert (len(record) == 0) == relocated
    if relocated:
        return
    message = str(record[0].message)
    assert "fewer than 4 differential times remain" in message
    # the others' own shift, without that of the event that left
    start = ex.catalog.origins.set_index("event_id")["depth"]
    moved = (origins["depth"] - start).drop(first).mean()
    said = float(re.search(r"moved (\d+) m as a whole", message)[1])
    assert said >= abs(moved) - 1
