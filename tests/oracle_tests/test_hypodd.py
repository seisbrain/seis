"""The rewrite against the original HypoDD and ph2dt (black-box binaries
run by :mod:`seis.test.reference.hypodd`) on synthetic catalogs.

Tolerances: hypoDD.reloc prints latitudes and longitudes to 1e-6 degrees
(0.1 m) and depths to 1 m. Each test states what it measured; its caps
follow the rule of PORTING.md: 1.3 x the measured value, and for printed
quantities at least the measured value plus one print unit plus 5%.

Origin times: the reference wrapper writes event.dat times to hundredths
of a second, which HypoDD reads into single precision (HHMMSSss above
2^24, from 17 h on, only to even hundredths), and hypoDD.reloc prints them
to hundredths (even hundredths from 17 h on). The catalogs given to both
programs therefore have origin times rounded to 20 ms, which both read
exactly; what remains is the print resolution (half of 10 or 20 ms) and
:data:`TIME_SLACK` for the different arithmetic of the origin-time
updates.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypodd_helpers import (
    PH,
    SMALL,
    assert_same,
    layers,
    noisy_dataset,
    relocate_in_file_frame,
    sets,
    table,
    with_arrivals,
    write_hypodd_files,
)
from obspy import UTCDateTime
from obspy.core.event import Arrival, Pick
from obspy.geodetics import gps2dist_azimuth
from seis._seis import hypodd as _hypodd
from shared import (
    PICK_WEIGHTS,
    hypodd_examples,
    make_synthetic,
    requires_reference,
    slow,
    station_table,
    weighted_picks_catalog,
)

import seis.io as sio
import seis.locate.hypodd as hypodd
from seis.core import to_catalog, to_tables
from seis.core._relative import DT_COLUMNS, catalog_differential_times
from seis.core.stations import channel_table
from seis.core.velocity import layered_model
from seis.locate.hypodd import io
from seis.locate.hypodd._catalog import schedule_array
from seis.test.reference import hypodd as reference
from seis.test.reference._programs import run_program
from seis.warnings import AdjustedWarning, DataSkippedWarning

pytestmark = requires_reference("ph2dt", "hypoDD")


#: Origin-time difference (s) beyond half the print resolution: the
#: largest measured on these catalogs is 2.9 ms (the origin-time updates
#: of the two programs differ by that much where their locations differ by
#: a metre or two). An exception to the cap rule, which would give 3.95
#: ms: 0.6 ms above the measurement, so that a 4 ms bias fails.
TIME_SLACK = 3.5e-3

#: ph2dt and hypoDD parameters of the small catalogs: the reference runs
#: both programs.
BOTH = PH | SMALL

#: Three sets of iterations for catalog times alone.
THREE_SETS = sets(
    *([4, 0, 0, np.inf, np.inf, 1, 0.5, w, np.inf, 70] for w in (np.inf, 6, 4))
)


def relocated(catalog, inventory, model, *, min_obs=8, settings=None, **kw):
    """The relocation with the differential times that
    ``hypodd.ph2dt_differential_times`` selects with the same ``min_obs``, as
    the reference runs ph2dt, then hypoDD."""
    own = dict(settings or {})
    ph = {k: own.pop(k) for k in ("maxdist",) if k in own}
    dt = hypodd.ph2dt_differential_times(
        catalog, inventory, min_obs=min_obs, settings=ph
    )
    return hypodd.relocate(
        catalog,
        inventory,
        model,
        differential_times=dt,
        min_obs=min_obs,
        settings=own,
        **kw,
    ).catalog


def rounded(dataset):
    """``dataset`` with origin times rounded to 20 ms."""
    catalog = to_catalog(dataset.catalog)
    for event in catalog:
        origin = event.preferred_origin()
        origin.time = UTCDateTime(round(origin.time.timestamp / 0.02) * 0.02)
    return replace(dataset, catalog=catalog)


@pytest.fixture
def noisy():
    return rounded(noisy_dataset())


def compare(a, b, h_max, z_max, err_max=None, t_slack=TIME_SLACK):
    """Check the horizontal and vertical differences (m) of the preferred
    origins of two relocated catalogs against ``h_max`` and ``z_max``,
    their origin times, and with ``err_max`` the relative difference of
    their errors; every event must be relocated."""
    n = 0
    for x, y in zip(a, b, strict=True):
        ox, oy = x.preferred_origin(), y.preferred_origin()
        assert str(ox.method_id) == str(oy.method_id) == "smi:local/seis/method/hypodd"
        h = gps2dist_azimuth(ox.latitude, ox.longitude, oy.latitude, oy.longitude)[0]
        dz = ox.depth - oy.depth
        assert np.isfinite([h, dz]).all()
        assert h < h_max and abs(dz) < z_max, (str(x.resource_id), h, dz)
        resolution = 0.02 if oy.time.hour >= 17 else 0.01
        assert abs(ox.time - oy.time) <= resolution / 2 + t_slack, (
            str(x.resource_id),
            ox.time - oy.time,
        )
        if err_max is not None:
            ux, uy = ox.origin_uncertainty, oy.origin_uncertainty
            ratio = ux.max_horizontal_uncertainty / uy.max_horizontal_uncertainty
            assert abs(ratio - 1) < err_max, ratio
            ratio = ox.depth_errors.uncertainty / oy.depth_errors.uncertainty
            assert abs(ratio - 1) < err_max, ratio
        n += 1
    assert n == len(a) == 12


@pytest.mark.parametrize("solver", ["svd", "lsqr"])
def test_catalog_relocation_matches(noisy, solver, tmp_path):
    kw = dict(BOTH, solver=solver)
    ours = relocated(noisy.catalog, noisy.inventory, noisy.model, **kw)
    theirs = reference.relocate(
        noisy.catalog, noisy.inventory, noisy.model, workdir=tmp_path, **kw
    )
    # Measured: SVD 1.70 m horizontally, 2.48 m in depth, errors within
    # 1.01% (0.22% after one iteration); LSQR 1.20 m and 0.95 m (no errors).
    # The error bound is wide because hypoDD reads the times of dt.ct, rounded
    # to 1 ms, and the port its own unrounded ones, which over the 12
    # iterations moves the port's errors by +0.02 to +0.53%, beside up to 0.5%
    # of print rounding (to 0.1 m; the smallest error is 10.1 m). Given the
    # oracle's dt.ct, the ratios are within -0.28 to +0.55%.
    caps = {"svd": (2.2, 3.5, 0.0131), "lsqr": (1.6, 1.3, None)}[solver]
    compare(ours, theirs, *caps)
    # ph2dt chose the same differential times.
    inputs_events = io.read_events(tmp_path / "event.dat")
    stations = io.read_stations(tmp_path / "station.dat")
    oracle_dt = io.read_dt_ct(
        tmp_path / "dt.ct", events=inputs_events, stations=stations
    )
    ours_dt = hypodd.ph2dt_differential_times(
        noisy.catalog,
        noisy.inventory,
        **PH,
    )
    assert len(ours_dt) == len(oracle_dt) > 1000
    position = {str(e.resource_id): i + 1 for i, e in enumerate(noisy.catalog)}
    mine = pd.DataFrame(
        {
            "id_1": ours_dt["event_id_1"].map(position),
            "id_2": ours_dt["event_id_2"].map(position),
            "station": ours_dt["station"],
            "phase": ours_dt["phase"],
            "dt": ours_dt["dt"],
        }
    )
    oracle_dt["dt"] = oracle_dt["travel_time_1"] - oracle_dt["travel_time_2"]
    key = ["id_1", "id_2", "station", "phase"]
    merged = mine.merge(oracle_dt, on=key, suffixes=("", "_oracle"))
    assert len(merged) == len(mine)
    # dt.ct prints travel times to 1 ms.
    np.testing.assert_allclose(merged["dt"], merged["dt_oracle"], atol=1.1e-3)


def _ph2dt_rows(tmp_path, ours, catalog):
    """The port's differential time table ``ours`` merged with the oracle's
    dt.ct (in ``tmp_path``) on event numbers, station and phase; asserts
    that both chose the same rows."""
    events = io.read_events(tmp_path / "event.dat")
    stations = io.read_stations(tmp_path / "station.dat")
    oracle = io.read_dt_ct(tmp_path / "dt.ct", events=events, stations=stations)
    position = {str(e.resource_id): i + 1 for i, e in enumerate(catalog)}
    mine = pd.DataFrame(
        {
            "id_1": ours["event_id_1"].map(position),
            "id_2": ours["event_id_2"].map(position),
            "station": ours["station"],
            "phase": ours["phase"],
            "weight": ours["weight"],
        }
    )
    merged = mine.merge(
        oracle, on=["id_1", "id_2", "station", "phase"], suffixes=("", "_oracle")
    )
    assert len(merged) == len(mine) == len(oracle)
    return merged


def test_arrival_weights_match_the_reference(noisy, tmp_path):
    """Picks weighted by their arrivals (some flagged negative, some named
    by two arrivals, some without a phase hint, and a later origin with
    arrivals of weight 0), read by the port through the shared core and
    by the oracle from the ObsPy objects: ph2dt makes the same pairs with
    the same weights, and the relocations agree."""
    data = with_arrivals(noisy)
    args = (data.catalog, data.inventory, data.model)
    kw = dict(BOTH, solver="lsqr", schedule=THREE_SETS)
    ours = relocated(*args, **kw)
    theirs = reference.relocate(*args, workdir=tmp_path, **kw)
    # (Its tables are read without picks; the output keeps the catalog's.)
    assert [len(e.picks) for e in theirs] == [len(e.picks) for e in data.catalog]
    # Measured 1.44 m horizontally and 1.19 m in depth.
    compare(ours, theirs, h_max=1.9, z_max=1.6)
    dt = hypodd.ph2dt_differential_times(
        *args[:2],
        **PH,
    )
    merged = _ph2dt_rows(tmp_path, dt, data.catalog)
    assert merged["weight"].nunique() > 10
    # dt.ct prints weights to 1e-4.
    np.testing.assert_allclose(merged["weight"], merged["weight_oracle"], atol=5.1e-5)


def test_tiny_negative_weights_keep_their_flag(tmp_path):
    """All picks of one event weigh -0.00001: ph2dt's flag of picks to use
    always, beyond max_obs. The oracle's phase.dat keeps the
    weight in full (four decimals would print -0.0000, an unflagged 0), so
    both programs keep every flagged pair."""
    data = make_synthetic(n_events=12, seed=3)
    data.catalog = to_catalog(data.catalog)
    first = data.catalog[0]
    origin = first.preferred_origin()
    for pick in first.picks:
        origin.arrivals.append(
            Arrival(pick_id=pick.resource_id, phase=pick.phase_hint, time_weight=-1e-5)
        )
    args = (data.catalog, data.inventory, data.model)
    ph = dict(PH, min_obs=2, max_obs=2)
    reference.relocate(*args, workdir=tmp_path, solver="lsqr", **ph)
    lines = (tmp_path / "phase.dat").read_text().splitlines()
    first = lines[1 : next(i for i, x in enumerate(lines) if i and x[0] == "#")]
    assert len(first) == len(origin.arrivals)
    assert {float(line.split()[2]) for line in first} == {-1e-5}
    dt = hypodd.ph2dt_differential_times(*args[:2], **ph)
    merged = _ph2dt_rows(tmp_path, dt, data.catalog)
    flagged = merged[merged["id_1"] == 1]
    assert flagged.groupby("id_2").size().min() > 20
    assert (merged[merged["id_1"] > 1].groupby(["id_1", "id_2"]).size() == 2).all()


def _rows(path):
    """The lines of a file the wrapper wrote, split, as (headers, rows)."""
    lines = path.read_text().splitlines()
    split = [line.split() for line in lines]
    return lines, [r for r in split if r[0] == "#"], [r for r in split if r[0] != "#"]


def test_reference_inputs_keep_exact_values(noisy, tmp_path):
    """The wrapper writes every number hypoDD and ph2dt relocate with in
    full, so the originals read the values the port uses. Before, it wrote
    event coordinates to 1e-4 degrees (about 10 m) and depths to 1 m, dt.cc
    times and corrections to 1 µs, catalog travel times to 1 ms, phase file
    travel times to 0.1 ms, weights to 1e-4, and station coordinates to
    1e-6 degrees and elevations to 0.1 m. All come back exactly and, for
    picks and differential times, in the rows they were given in, with a dt
    that prints with an exponent and weights below 1e-4; both programs
    run on the files, and every line fits their readers (probed on the
    binaries: 220 characters in hypoDD's dt.cc, dt.ct and event file, 180
    in ph2dt's phase file, 90 in its station file)."""
    from seis.core.stations import channel_table, first_channels, receiver_elevation
    from seis.test.reference import km_model

    catalog, model = to_catalog(noisy.catalog), noisy.model
    rng = np.random.default_rng(5)
    stations = station_table(noisy.inventory)
    stations["elevation"] = rng.uniform(-100.0, 900.0, len(stations))
    picks = []
    for event in catalog:
        origin = event.preferred_origin()
        for pick in event.picks:
            w = rng.uniform(0.1, 1.0) if picks else 3.3e-5
            picks.append(((pick.time.ns - origin.time.ns) / 1e9, w))
            origin.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=w))
    dt = catalog_differential_times(noisy.catalog, max_separation=100000.0)
    pair, _ = pd.factorize(dt["event_id_1"] + " " + dt["event_id_2"])
    assert (np.diff(pair) >= 0).all()  # (the files group the rows by pair)
    values = dt["dt"].to_numpy() + rng.normal(0, 0.004, len(dt))
    values[0] = -1.2345678901234567e-7
    weight = rng.uniform(0.3, 1.0, len(dt))
    weight[1] = 3.3e-5
    otc = (pair - 2) * 1.234567e-6
    tt2 = rng.uniform(1.0, 9.0, len(dt))
    dt = dt.assign(
        dt=values,
        weight=weight,
        origin_time_correction=otc,
        travel_time_1=values + tt2,
        travel_time_2=tt2,
    )
    kw = dict(BOTH, workdir=tmp_path, solver="lsqr")
    datum = float(km_model(model)["depth"].values[0])
    stas = first_channels(channel_table(stations))
    elevation = receiver_elevation(stas) + datum * 1000.0
    origins = [e.preferred_origin() for e in catalog]
    coordinates = [(o.latitude, o.longitude, o.depth / 1000.0 - datum) for o in origins]
    limits = {"event.dat": 220, "dt.cc": 220, "dt.ct": 220, "phase.dat": 180}
    limits["station.dat"] = 90
    for catalog_dt in (None, dt):
        reference.relocate(
            catalog, stations, model, cross_dt=dt, catalog_dt=catalog_dt, **kw
        )
        for name, limit in limits.items():
            if (tmp_path / name).exists():
                assert max(map(len, _rows(tmp_path / name)[0])) <= limit, name
        _, _, rows = _rows(tmp_path / "event.dat")
        assert [tuple(map(float, r[2:5])) for r in rows] == coordinates
        _, _, rows = _rows(tmp_path / "station.dat")
        written = sorted(tuple(map(float, r[1:])) for r in rows)
        given = zip(stas["latitude"], stas["longitude"], elevation, strict=True)
        assert written == sorted(given)
        _, heads, rows = _rows(tmp_path / "dt.cc")
        assert [float(h[3]) for h in heads] == pd.unique(otc).tolist()
        written = [(float(r[1]), float(r[2])) for r in rows]
        assert written == list(zip(values.tolist(), weight.tolist(), strict=True))
        if catalog_dt is None:
            # ph2dt's input: coordinates, travel times and weights.
            _, heads, rows = _rows(tmp_path / "phase.dat")
            assert [tuple(map(float, h[7:10])) for h in heads] == coordinates
            assert [(float(r[1]), float(r[2])) for r in rows] == picks
            continue
        _, _, rows = _rows(tmp_path / "dt.ct")
        written = [(float(r[1]), float(r[2]), float(r[3])) for r in rows]
        tt1 = (values + tt2 - otc).tolist()
        assert written == list(zip(tt1, tt2.tolist(), weight.tolist(), strict=True))


def test_reference_keeps_the_first_of_repeated_pick_ids(tmp_path):
    """A pick repeated under the same resource id, moved to another station
    0.5 s after that station's real P pick and listed before it, is
    ignored by the port and the oracle alike (a repeated pick id keeps its
    first pick, before any station or phase selection): both read the
    real pick at that station."""
    from copy import deepcopy

    data = make_synthetic(n_events=12, seed=3)
    data.catalog = to_catalog(data.catalog)
    event = data.catalog[0]
    picks = event.picks
    first = picks[0]
    j = next(
        i
        for i, p in enumerate(picks)
        if i > 0
        and p.phase_hint == "P"
        and p.waveform_id.station_code != first.waveform_id.station_code
    )
    real = picks[j]
    copy = deepcopy(first)
    copy.resource_id = first.resource_id
    copy.waveform_id = deepcopy(real.waveform_id)
    copy.phase_hint = "P"
    copy.time = real.time + 0.5
    picks.insert(j, copy)
    args = (data.catalog, data.inventory, data.model)
    reference.relocate(*args, workdir=tmp_path, solver="lsqr", **PH)
    stations = io.read_stations(tmp_path / "station.dat")
    _, oracle = io.read_phase(tmp_path / "phase.dat", stations=stations)
    origin = event.preferred_origin().time
    expected = real.time - origin
    code = real.waveform_id.station_code
    at = oracle[(oracle["event_id"] == 1) & (oracle["phase"] == "P")]
    at = at[at["station"].str.endswith(code)]
    np.testing.assert_allclose(at["time"], [expected], atol=5e-5)
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    mine = dt[(dt["event_id_1"] == str(event.resource_id)) & (dt["phase"] == "P")]
    mine = mine[mine["station"] == code]
    assert len(mine)
    np.testing.assert_allclose(mine["travel_time_1"], expected, atol=1e-6)


def test_moved_stations_match(noisy, tmp_path):
    """A station with an epoch elsewhere: both programs place it at its first
    listed channel, select the same pairs and relocate alike, with picks and
    with a differential time table. The picks of an event whose picks have no
    ids all count."""
    table = channel_table(noisy.inventory)
    first = table["station"] == table["station"][0]
    start = min(e.preferred_origin().time for e in noisy.catalog) - 60
    noisy = replace(noisy, catalog=to_catalog(noisy.catalog))
    picks = noisy.catalog[0].picks
    for origin in noisy.catalog[0].origins:
        origin.arrivals = []
    for pick in picks:
        pick.resource_id = None
    picks.insert(
        0, Pick(time=start - 60, phase_hint="PKP", waveform_id=picks[0].waveform_id)
    )
    assert picks[0].waveform_id.station_code == table["station"][0]
    old = table[first].assign(time_max=start.datetime)
    old["latitude"] += 0.1
    new = table.assign(time_min=table["time_min"].mask(first, start.datetime))
    args = (noisy.catalog, pd.concat([new, old]), noisy.model)
    kw = dict(BOTH, solver="lsqr")
    ours = relocated(*args, **kw)
    theirs = reference.relocate(*args, workdir=tmp_path, **kw)
    # The caps of test_catalog_relocation_matches, whose run this is.
    compare(ours, theirs, 2.1, 2.1)
    here = io.read_stations(tmp_path / "station.dat")
    assert len(here) == table["station"].nunique()
    assert here["latitude"][0] == pytest.approx(table["latitude"][0], abs=1e-6)
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    _ph2dt_rows(tmp_path, dt, noisy.catalog)
    theirs = reference.relocate(
        *args, catalog_dt=dt, workdir=tmp_path / "dt", **SMALL, solver="lsqr"
    )
    # Measured: 2.22 m horizontally and 0.95 m in depth, the same as without
    # the move (dt.ct, written from the table, rounds its times to 1 ms).
    compare(ours, theirs, 2.9, 2.1)
    again = io.read_stations(tmp_path / "dt" / "station.dat")
    pd.testing.assert_frame_equal(again, here)


def test_data_without_channel_codes_match(noisy, tmp_path):
    """Differential times without channel codes, as in dt.ct files, at
    stations with two sensors 100 m apart in depth: both programs use them
    all, at the first listed, and relocate as with one sensor."""
    table = channel_table(noisy.inventory)
    sensors = [table.assign(location="00"), table.assign(location="10", depth=100.0)]
    both = pd.concat(sensors)
    dt = hypodd.ph2dt_differential_times(noisy.catalog, table, **PH)
    dt = dt.assign(location="", channel="")
    args = (noisy.catalog, both, noisy.model)
    kw = dict(SMALL, solver="lsqr")
    with pytest.warns(AdjustedWarning, match="the first listed, used"):
        ours = hypodd.relocate(*args, differential_times=dt, **kw).catalog
    with pytest.warns(AdjustedWarning, match="the first listed, used"):
        theirs = reference.relocate(*args, catalog_dt=dt, workdir=tmp_path, **kw)
    # The caps of test_moved_stations_match, whose table this is.
    compare(ours, theirs, 2.9, 2.1)
    here = io.read_stations(tmp_path / "station.dat")
    np.testing.assert_allclose(
        here["elevation"], table.drop_duplicates("station")["elevation"]
    )


def test_reference_reads_travel_time_columns(noisy, tmp_path):
    """A catalog table with travel_time_1 and travel_time_2 is written to
    dt.ct with those travel times (not dt and 0); times that disagree with
    dt are an error, as in the port."""
    args = (noisy.catalog, noisy.inventory, noisy.model)
    dt = hypodd.ph2dt_differential_times(
        *args[:2],
        **PH,
    )
    kw = dict(BOTH, solver="lsqr", catalog_dt=dt)
    reference.relocate(*args, workdir=tmp_path, **kw)
    merged = _ph2dt_rows(tmp_path, dt, noisy.catalog)
    assert dt["travel_time_2"].min() > 1.0
    events = io.read_events(tmp_path / "event.dat")
    stations = io.read_stations(tmp_path / "station.dat")
    written = io.read_dt_ct(tmp_path / "dt.ct", events=events, stations=stations)
    # (The rows are in the table's order.)
    for column in ("travel_time_1", "travel_time_2"):
        np.testing.assert_array_equal(written[column], dt[column])
    assert len(merged) == len(dt)
    bad = dt.assign(travel_time_2=dt["travel_time_2"] + 0.01)
    with pytest.raises(ValueError, match="travel_time_1 - travel_time_2"):
        reference.relocate(*args, **{**kw, "catalog_dt": bad})


def test_cross_correlation_and_datum_match(noisy, tmp_path):
    """Cross-correlation data, catalog data given as a table, and a model
    whose top is 1500 m above sea level (stations below it are put on
    it)."""
    model = layered_model(noisy.model.depth - 1500.0, noisy.model.vp, noisy.model.vs)
    dt = hypodd.ph2dt_differential_times(
        noisy.catalog,
        noisy.inventory,
        **PH,
    )[DT_COLUMNS]
    cc = dt.assign(weight=0.8)
    kw = dict(solver="svd")
    ours = hypodd.relocate(
        noisy.catalog,
        noisy.inventory,
        model,
        differential_times=pd.concat([dt, cc.assign(kind="cc")]),
        **SMALL,
        **kw,
    ).catalog
    theirs = reference.relocate(
        noisy.catalog,
        noisy.inventory,
        model,
        workdir=tmp_path,
        catalog_dt=dt,
        cross_dt=cc,
        **BOTH,
        **kw,
    )
    # Measured 0.71 m horizontally, 0.81 m in depth, errors within 0.45%.
    compare(ours, theirs, h_max=0.93, z_max=1.9, err_max=0.0059)
    # The model top is the datum: depths and elevations in the files are
    # relative to it.
    events = io.read_events(tmp_path / "event.dat")
    first = noisy.catalog[0].preferred_origin()
    assert events["depth"][0] == pytest.approx(first.depth + 1500.0, abs=1e-6)
    stations = io.read_stations(tmp_path / "station.dat")
    assert (stations["elevation"] == -1500.0).all()


def test_origin_time_corrections_match(noisy, tmp_path):
    """Origin time corrections on catalog and cross-correlation rows, some
    changing within a pair: the port relocates DT - OTC once, as with the
    times corrected beforehand, and the reference wrapper writes them so
    that the compiled hypoDD agrees (dt.cc's OTC, a pair line per pair and
    correction; dt.ct's first travel time less the correction)."""
    dt = hypodd.ph2dt_differential_times(
        noisy.catalog,
        noisy.inventory,
        **PH,
    )
    rng = np.random.default_rng(8)
    otc = rng.choice([0.0, 0.004, -0.006], len(dt))
    ct = dt.assign(origin_time_correction=otc)
    cc = dt[DT_COLUMNS].assign(weight=0.8, kind="cc", origin_time_correction=otc[::-1])
    table = pd.concat([ct, cc])
    corrected = pd.concat(
        [
            dt.assign(dt=dt["dt"] - otc, travel_time_1=dt["travel_time_1"] - otc),
            cc.assign(dt=cc["dt"] - otc[::-1]).drop(columns="origin_time_correction"),
        ]
    )
    kw = dict(solver="svd")
    args = (noisy.catalog, noisy.inventory, noisy.model)
    ours = hypodd.relocate(*args, differential_times=table, **SMALL, **kw).catalog
    same = hypodd.relocate(*args, differential_times=corrected, **SMALL, **kw).catalog
    plain = hypodd.relocate(
        *args,
        differential_times=pd.concat([dt, cc.drop(columns="origin_time_correction")]),
        **SMALL,
        **kw,
    ).catalog
    compare(ours, same, h_max=1e-6, z_max=1e-6, err_max=1e-9)
    moved = [
        abs(a.preferred_origin().depth - b.preferred_origin().depth)
        for a, b in zip(ours, plain, strict=True)
    ]
    assert max(moved) > 1.0
    theirs = reference.relocate(
        *args,
        workdir=tmp_path,
        catalog_dt=ct,
        cross_dt=cc,
        **BOTH,
        **kw,
    )
    # Measured 0.55 m horizontally against hypoDD built in double precision.
    # The usual build is in single precision: its epicenters lie on steps of
    # 0.65 m in longitude and 0.42 m in latitude, and the compiler decides
    # which way they round. Half a step of each on top is an allowance that
    # held for the 12 builds tried, not a bound (PORTING.md, Validation).
    # 0.69 m in depth, errors within 0.53%.
    origin = noisy.catalog[0].preferred_origin()
    half_lat = np.spacing(np.float32(abs(origin.latitude))) / 2
    half_lon = np.spacing(np.float32(abs(origin.longitude))) / 2
    rounding = 111195.0 * np.hypot(
        half_lat, half_lon * np.cos(np.radians(origin.latitude))
    )
    compare(ours, theirs, h_max=0.55 + rounding, z_max=1.6, err_max=0.0069)
    events = io.read_events(tmp_path / "event.dat")
    stations = io.read_stations(tmp_path / "station.dat")
    written = io.read_dt_cc(tmp_path / "dt.cc", events=events, stations=stations)
    assert len(written) == len(cc)
    assert set(np.round(written["origin_time_correction"], 6)) == {0.0, 0.004, -0.006}


@pytest.mark.parametrize(
    "settings", [{"minds": 9000.0}, {"maxds": 25000.0}, {"maxgap": 70.0}]
)
def test_station_limits_are_from_the_first_event(noisy, settings, tmp_path):
    """hypoDD measures MINDS, MAXDS and MAXGAP from the first event of a pair,
    seis from the middle of the two (PORTING.md): with the times that the first
    event's distances and gap leave, and no limit, seis gives its locations.
    Measured at most 2.51 m horizontally, 3.06 m in depth, 3.6 ms in origin time
    beyond the print resolution and errors within 0.74%; with its own rule seis
    is up to 250 m away."""
    args = (noisy.catalog, noisy.inventory, noisy.model)
    ((name, limit),) = settings.items()
    one = THREE_SETS.iloc[:1]
    kw = BOTH | dict(schedule=one)
    theirs = reference.relocate(
        *args, workdir=tmp_path, **(kw | dict(settings=PH["settings"] | settings))
    )
    dt = hypodd.ph2dt_differential_times(*args[:2], **PH)
    origins = to_tables(noisy.catalog).origins.set_index("event_id")
    stations = station_table(noisy.inventory).set_index("station")
    from_first = [
        gps2dist_azimuth(*origins.loc[e, xy], *stations.loc[s, xy])[:2]
        for xy in [["latitude", "longitude"]]
        for e, s in zip(dt["event_id_1"], dt["station"], strict=True)
    ]
    dt[["distance", "azimuth"]] = from_first
    if name == "maxgap":
        pairs = dt.groupby(["event_id_1", "event_id_2"])["azimuth"]
        kept = pairs.transform(lambda a: _largest_gap(a) <= limit)
    else:
        kept = dt["distance"] >= limit if name == "minds" else dt["distance"] <= limit
    assert 0 < kept.sum() < len(dt)
    ours = hypodd.relocate(
        *args, differential_times=dt[kept], schedule=one, **SMALL
    ).catalog
    compare(ours, theirs, h_max=3.3, z_max=4.0, t_slack=4.7e-3, err_max=0.0096)


def _largest_gap(azimuth) -> float:
    a = np.sort(np.unique(azimuth))
    return np.diff(np.append(a, a[0] + 360.0)).max()


def test_defaults_match_the_reference(tmp_path):
    """The default call (SVD, ph2dt's MAXDIST 500000 m and hypoDD's DIST
    150000 m, which drops two of the stations out to 160000 m), and the same
    with `THREE_SETS`. The distant stations widen the differences: measured
    1.80 m horizontally, 1.71 m in depth, 4.36 ms in origin time beyond the
    print resolution and errors within 0.44% with `THREE_SETS` (0.70% with the
    default sets, which are not checked)."""
    dataset = rounded(
        make_synthetic(
            n_events=12, n_stations=32, seed=3, station_radius=160000.0, pick_noise=0.01
        )
    )
    args = (dataset.catalog, dataset.inventory, dataset.model)
    caps = dict(h_max=2.35, z_max=2.7, t_slack=5.6e-3)
    kw = dict(schedule=THREE_SETS)
    theirs = reference.relocate(*args, workdir=tmp_path / "three", **kw)
    compare(relocated(*args, **kw), theirs, err_max=0.0057, **caps)
    theirs = reference.relocate(*args, workdir=tmp_path)
    compare(relocated(*args), theirs, **caps)
    events = io.read_events(tmp_path / "event.dat")
    stations = io.read_stations(tmp_path / "station.dat")
    oracle_dt = io.read_dt_ct(tmp_path / "dt.ct", events=events, stations=stations)
    assert len(hypodd.ph2dt_differential_times(*args[:2])) == len(oracle_dt) > 1000
    assert io.read_ph2dt_inp(tmp_path / "ph2dt.inp")["settings"]["maxdist"] == 5e5
    inp = io.read_hypodd_inp(tmp_path / "hypoDD.inp")
    assert inp["max_station_distance"] == 150000.0
    assert inp["solver"] == "svd"
    log = (tmp_path / "hypoDD.log").read_text(errors="replace")
    assert "# stations < maxdist =     30" in log


def test_borehole_stations_under_a_velocity_inversion(tmp_path):
    """HypoDD puts stations below the top of the model on it, so a
    borehole under a fast lid never gets the refracted path along the
    lid's base: the port does the same, and the residuals of one
    iteration agree."""
    model = layered_model([0.0, 5000.0], [8000.0, 4000.0], [4600.0, 2300.0])
    dataset = make_synthetic(
        n_events=10,
        n_stations=12,
        velocity_model=model,
        depth_min=6000.0,
        depth_max=9000.0,
        seed=5,
        pick_noise=0.01,
    )
    stations = station_table(dataset.inventory)
    deep = np.arange(len(stations)) % 2 == 0
    stations.loc[deep, "elevation"] = -6000.0
    it = sets([1, 0, 0, np.inf, np.inf, 1.0, 0.5, np.inf, np.inf, 70])
    kw = dict(BOTH, solver="lsqr", schedule=it)
    reference.relocate(dataset.catalog, stations, model, workdir=tmp_path, **kw)
    assert "neg. elevation (set to 0) =    6" in (tmp_path / "hypoDD.log").read_text(
        errors="replace"
    )
    res = io.read_res(tmp_path / "hypoDD.res")
    events = io.read_events(tmp_path / "event.dat")
    sta = io.read_stations(tmp_path / "station.dat")
    arrays = io._event_columns(events)
    codes = io._codes(sta)
    columns = io._floats(sta, ("latitude", "longitude", "elevation"))
    dt = _hypodd.parse_dt_ct((tmp_path / "dt.ct").read_text(), arrays["id"], codes)
    out = _hypodd.relocate(
        arrays,
        columns,
        *layers(model),
        catalog_dt=dt,
        max_station_distance=200000.0,
        min_obs=4,
        solver="lsqr",
        schedule=schedule_array(it),
    )
    r = out["residuals"]
    port = pd.DataFrame(
        {
            "station": np.asarray(codes)[r["station"]],
            "id_1": arrays["id"][r["event_1"]],
            "id_2": arrays["id"][r["event_2"]],
            "kind": r["kind"],
            "port": r["residual"],
        }
    )
    merged = res.merge(port, on=["station", "id_1", "id_2", "kind"])
    assert len(merged) == len(res) == len(port) > 400
    on_deep = merged["station"].isin(np.asarray(codes)[deep])
    assert on_deep.sum() > 200
    # Residuals of about a second agree to a few ms (the oracle prints
    # them to 1e-6 ms, but computes in single precision).
    diff = (merged["residual"] - merged["port"]).abs()
    assert diff[on_deep].median() < 2e-3 and diff[~on_deep].median() < 2e-3
    assert merged["residual"].abs().median() > 0.2
    # Kept at 6000 m, the deep stations would see different times: those of the
    # lower layer (4000 and 2300 m/s), direct or along the lid's base.
    rows = merged[on_deep]
    sites = pd.DataFrame(columns, index=codes).loc[rows["station"]]
    at = pd.DataFrame(arrays).set_index("id")
    wave = np.where(rows["kind"] == 4, "vs", "vp")
    lid, below = (np.array([model[w][k] for w in wave]) for k in (0, 1))

    def buried(event):
        ev = at.loc[rows[event]]
        distance = [
            gps2dist_azimuth(*a)[0]
            for a in zip(
                *(ev[c].to_numpy() for c in ("latitude", "longitude")),
                *(sites[c].to_numpy() for c in ("latitude", "longitude")),
                strict=True,
            )
        ]
        depth = ev["depth"].to_numpy()
        direct = np.hypot(distance, depth - 6000.0) / below
        legs = (depth - 5000.0) + (6000.0 - 5000.0)
        head = np.array(distance) / lid + legs * np.sqrt(1 / below**2 - 1 / lid**2)
        return np.minimum(direct, head)

    # (a residual is the observed difference less the computed one)
    observed = rows.merge(
        pd.DataFrame(
            {
                "station": np.asarray(codes)[dt["station"]],
                "id_1": arrays["id"][dt["event_1"]],
                "id_2": arrays["id"][dt["event_2"]],
                "kind": dt["phase"] + 3,
                "difference": dt["travel_time_1"] - dt["travel_time_2"],
            }
        ),
        on=["station", "id_1", "id_2", "kind"],
    )
    assert len(observed) == len(rows)
    computed = observed["difference"].to_numpy() - rows["residual"].to_numpy()
    kept = buried("id_1") - buried("id_2")
    assert np.median(np.abs(kept - computed)) > 0.1


def test_reference_argument_errors(noisy, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from seis.exceptions import ProgramError
    from seis.test.reference.hypodd import core as reference_core

    args = (noisy.catalog, noisy.inventory, noisy.model)
    with pytest.raises(ValueError, match="give cross_dt"):
        reference.relocate(*args, use_catalog=False)
    with pytest.raises(ValueError, match="solver must be"):
        reference.relocate(*args, solver="qr")
    dt = hypodd.ph2dt_differential_times(*args[:2], min_obs=4)
    with pytest.raises(ValueError, match="no differential time data"):
        reference.relocate(*args, catalog_dt=dt.iloc[:0], workdir=tmp_path)
    monkeypatch.setattr(reference_core, "MAX_SVD_EVENTS", 5)
    with pytest.raises(ValueError, match="at most 5 events"):
        reference.relocate(*args, solver="svd")
    # A hypoDD run that writes no hypoDD.reloc is an error.
    monkeypatch.setattr(
        reference_core,
        "run_program",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="failed"),
    )
    with pytest.raises(ProgramError):
        reference.relocate(*args, catalog_dt=dt, solver="lsqr")


def test_neighbours_without_a_pair_do_not_count(tmp_path):
    """Events that share few picks: each is linked to max_neighbors others of
    min_obs observations, as by ph2dt with a MINLNK of MINOBS (as the wrapper
    has it). With a lower MINLNK ph2dt links fewer."""
    ds = make_synthetic(
        n_events=60, n_stations=16, pick_noise=0.01, event_radius=1500.0, seed=1
    )
    tables = to_tables(ds.catalog)
    kept = np.random.default_rng(1).random(len(tables.picks)) > 0.55
    catalog = to_catalog(tables.replace(picks=tables.picks[kept]))
    args = (catalog, ds.inventory, ds.model)
    reference.relocate(
        *args, solver="lsqr", schedule=hypodd.SCHEDULE.iloc[:1], workdir=tmp_path
    )
    mine = _canonical(hypodd.ph2dt_differential_times(*args[:2]))
    theirs = _canonical(_oracle_dt_frame(tmp_path / "dt.ct", *args))
    pairs = mine.index.droplevel(["station", "phase"]).unique()
    assert set(mine.index) == set(theirs.index) and len(pairs) > 300
    control = tmp_path / "ph2dt.inp"
    inp = io.read_ph2dt_inp(control)
    files = {k: inp.pop(k) for k in ("station_file", "phase_file")}
    assert inp["settings"]["minlnk"] == inp["min_obs"] == 8
    text = control.read_text()
    io.write_ph2dt_inp(path=control, **files)  # (the defaults of both)
    run_program("ph2dt", ["ph2dt.inp"], cwd=tmp_path)
    assert (tmp_path / "dt.ct").read_text().count("#") == len(pairs)
    assert text.count(" 8 8 50") == 1
    control.write_text(text.replace(" 8 8 50", " 1 8 50"))
    run_program("ph2dt", ["ph2dt.inp"], cwd=tmp_path)
    text = (tmp_path / "dt.ct").read_text()
    assert text.count("#") < 0.5 * len(pairs)


def _oracle_dt_frame(path, catalog, inventory, model):
    """The oracle's dt.ct as a ``catalog_dt`` DataFrame (dt = TT1 - TT2, as
    printed: to 1 ms), mapped back as the reference wrapper numbered the
    events and coded the stations (not by the port's reading)."""
    from seis.core._relative import event_numbers, station_codes

    numbers = event_numbers(catalog)
    stations = station_table(inventory)
    keys = list(zip(stations["network"], stations["station"], strict=True))
    codes = station_codes(keys, 7)
    by_code = {codes[k]: k for k in keys}
    events = pd.DataFrame({"id": list(numbers.values())})
    d = io.read_dt_ct(
        path, events=events, stations=pd.DataFrame({"code": list(by_code)})
    )
    by_number = {v: k for k, v in numbers.items()}
    return pd.DataFrame(
        {
            "event_id_1": d["id_1"].map(by_number),
            "event_id_2": d["id_2"].map(by_number),
            "network": [by_code[c][0] for c in d["station"]],
            "station": [by_code[c][1] for c in d["station"]],
            "location": "",
            "channel": "",
            "phase": d["phase"],
            "dt": d["travel_time_1"] - d["travel_time_2"],
            "weight": d["weight"],
            "kind": "ct",
        }
    )


def _canonical(dt):
    """``dt`` keyed by (smaller event id, larger event id, station, phase)
    with the time difference oriented accordingly."""
    swap = dt["event_id_1"].astype(str) > dt["event_id_2"].astype(str)
    a = dt["event_id_1"].where(~swap, dt["event_id_2"]).astype(str)
    b = dt["event_id_2"].where(~swap, dt["event_id_1"]).astype(str)
    out = pd.DataFrame(
        {
            "a": a,
            "b": b,
            "station": dt["station"],
            "phase": dt["phase"],
            "dt": np.where(swap, -dt["dt"], dt["dt"]),
        }
    )
    return out.set_index(["a", "b", "station", "phase"])["dt"]


@slow
def test_500_events_match_the_reference(tmp_path):
    """500 events with LSQR, the port's own pipeline against
    the reference's. Caps by the rule of PORTING.md (1.3 x measured, and
    at least measured + one print unit + 5% for printed quantities).

    The port's ph2dt against the original's dt.ct: the observation sets
    differ at near-tie neighbours (measured 31 observations only in the
    port's and 30 only in the oracle's, beside 151,876 in common), and the
    common time differences by the oracle's 1 ms printing (measured RMS
    0.41 ms, max 1.00 ms).

    Relocations: with its own differential times the port agrees with
    the oracle to 1.95 m horizontally and 5.52 m in depth (poorly
    constrained depths). Given the oracle's dt.ct instead, it agrees to
    0.69 m and 3.80 m, and the change of input alone moves some depths by
    4.02 m. (While the wrapper rounded the phase file's travel times to
    0.1 ms, and hypoDD started from ph2dt's event.dat, rounded to 1e-4
    degrees, the sets differed by 133 and 82 observations, and the port's
    own times by up to 15.1 m in depth. The bound on the oracle's dt.ct was
    2.66 m in depth then, and is 5.0 m now that hypoDD's inputs are written in
    full: a change of the inputs, not of the port.)"""
    n = 500
    ds = make_synthetic(
        n_events=n,
        n_stations=30,
        pick_noise=0.01,
        event_radius=170.0 * n ** (1 / 3),
        seed=3,
    )
    args = (ds.catalog, ds.inventory, ds.model)
    kw = dict(solver="lsqr", schedule=THREE_SETS)
    reference.relocate(*args, workdir=tmp_path, **kw)
    oracle_dt = _oracle_dt_frame(tmp_path / "dt.ct", *args)
    mine, theirs = (
        _canonical(hypodd.ph2dt_differential_times(*args[:2])),
        _canonical(oracle_dt),
    )
    assert mine.index.is_unique and theirs.index.is_unique
    common = mine.index.intersection(theirs.index)
    only_mine, only_theirs = len(mine) - len(common), len(theirs) - len(common)
    diff = (mine[common] - theirs[common]).to_numpy()
    rms, worst = np.sqrt(np.mean(diff**2)), np.abs(diff).max()
    assert len(common) > 150_000
    assert only_mine < 41 and only_theirs < 39, (only_mine, only_theirs)
    assert rms < 0.54e-3 and worst < 2.1e-3, (rms, worst)

    events = io.read_events(tmp_path / "event.dat")
    oracle = io.read_reloc(tmp_path / "hypoDD.reloc").set_index("id")
    oracle = oracle.loc[events["id"]]
    assert len(oracle) == n
    own = table(relocated(*args, **kw))
    same = table(hypodd.relocate(*args, differential_times=oracle_dt, **kw).catalog)
    cos = np.cos(np.radians(oracle["latitude"].mean()))

    def apart(a, b):
        dh = np.hypot(
            (a["latitude"].to_numpy() - b["latitude"].to_numpy()) * 111195.0,
            (a["longitude"].to_numpy() - b["longitude"].to_numpy()) * 111195.0 * cos,
        )
        return dh, a["depth"].to_numpy() - b["depth"].to_numpy()

    for name, run, caps in [("own", own, (2.6, 7.2)), ("same", same, (0.9, 5.0))]:
        h, z = apart(run, oracle)
        assert np.isfinite(h).all() and np.isfinite(z).all()
        assert h.max() < caps[0] and np.abs(z).max() < caps[1], (name, h.max(), z)
    _, moved_z = apart(own, same)
    assert 3.0 < np.abs(moved_z).max() < 5.3


class TestNumbering:
    """The wrapper numbers events by position, keyed as the tables name
    events (``x#2`` for a repeated id, a content id without one), in
    event.dat, phase.dat, dt.cc and back from hypoDD.reloc. (The wrapper of
    this program; it replaces the ``write_inputs`` of the core branch's.)"""

    @staticmethod
    def _written(path):
        event = [int(line.split()[-1]) for line in (path / "event.dat").open()]
        phase = [
            int(line.split()[-1])
            for line in (path / "phase.dat").open()
            if line[0] == "#"
        ]
        pairs = {
            tuple(int(x) for x in line.split()[1:3])
            for line in (path / "dt.cc").open()
            if line[0] == "#"
        }
        return event, phase, pairs

    def _check(self, cat, inventory, model, path):
        from seis.core._relative import catalog_differential_times, event_numbers

        dt = catalog_differential_times(cat, max_separation=100000.0)
        out = reference.relocate(
            cat,
            inventory,
            model,
            cross_dt=dt,
            workdir=path,
            **BOTH,
        )
        numbers = event_numbers(cat)
        n = len(cat)
        assert list(numbers.values()) == list(range(1, n + 1))
        event, phase, pairs = self._written(path)
        assert event == phase == list(range(1, n + 1))
        assert {x for pair in pairs for x in pair} == set(event)
        assert len(pairs) == len(dt[["event_id_1", "event_id_2"]].drop_duplicates())
        # Every event got its relocated origin back.
        assert all(len(e.origins) == 2 for e in out)
        return numbers

    def test_repeated_ids(self, noisy, tmp_path):
        cat = noisy.catalog[:6] + to_catalog(noisy.catalog[:1])
        numbers = self._check(cat, noisy.inventory, noisy.model, tmp_path)
        assert list(numbers)[6] == f"{cat[0].resource_id.id}#2"

    def test_event_without_id(self, noisy, tmp_path):
        cat = to_catalog(noisy.catalog)
        cat.events[1].resource_id = None
        numbers = self._check(cat, noisy.inventory, noisy.model, tmp_path)
        assert list(numbers)[1].startswith("smi:local/seis/tables/event/")


def _iterations_match(iterations, log):
    """HypoDD's own table of iterations: the counts, and the other values within a
    print unit (1 %, ms or m), the shifts of the events 0.05 % more (single
    precision; measured 1.12 m of the first, of 1500 m)."""
    lines = log.read_text(encoding="latin-1").splitlines()
    heads = [i for i, line in enumerate(lines) if line.split()[:2] == ["IT", "EV"]]
    kinds = [k for k in ("CT", "CC") if k in lines[heads[0]].split()]
    # (all the original's columns: without their kind where it has just one)
    names = [
        *("iteration", "successful", "event_fraction"),
        *(f"{k.lower()}_fraction" for k in kinds),
        *(f"{c}_{k.lower()}" for k in kinds for c in ("rms", "change")),
        *("station", "x_shift", "y_shift", "depth_shift", "time_shift"),
        *("centroid_shift", "n_air_quakes"),
    ]
    rows = [[float(v) for v in lines[i + 2].split()] for i in heads]
    theirs = pd.DataFrame(rows, columns=names)
    assert (theirs["iteration"] == theirs["successful"]).all()
    theirs = theirs.drop(columns=["successful", "station"])
    theirs = theirs.loc[:, ~theirs.columns.str.startswith("change")]
    assert len(theirs) > 3 and set(iterations["cluster"]) == {1}
    for name in ("iteration", "n_air_quakes"):
        assert iterations[name].tolist() == theirs.pop(name).tolist()
    for name, values in theirs.items():
        unit = 1e2 if name.endswith("_fraction") else 1.0
        unit = 1e3 if name.startswith(("rms", "time")) else unit
        off = np.abs(iterations[name] * unit - values)
        part = 5e-4 if name in ("x_shift", "y_shift", "depth_shift") else 0.0
        assert (off < 1.0 + part * values).all(), name


@pytest.mark.parametrize(
    ("data", "top_shift"),
    [("both", 0.0), ("ct", 0.0), ("cc", 0.0), ("ct", -1500.0), ("ct", 1500.0)],
)
def test_read_inputs_matches_the_compiled_hypodd(tmp_path, data, top_shift):
    """
    relocate(**io.read_inputs("hypoDD.inp")) against the compiled hypoDD
    on the same files (SVD), for each data selection. dt.cc has pairs of
    unknown origin time correction (-999), which both drop, also with
    cross-correlation data only: read as 0 there, they put 16 to 48 more cc P
    times per event into the port than into hypoDD, and moved events by up to
    7 m. The layer tops moved by ``top_shift`` m (events and stations
    stay) check the frame: hypoDD's surface is depth 0 whatever the first
    top, so stations at elevation 0 under a top of -1500 m stay inside the
    model (with the first top as the surface, depths differed by up to
    391 m). Locations agree within 3 m (hypoDD's single precision) and the
    data counts within 3: reweighting in single precision moves a few
    observations across the residual cutoffs.
    """
    from seis.test.reference._programs import run_program

    kinds = {"both": ("cc", "ct"), "ct": ("ct",), "cc": ("cc",)}[data]
    write_hypodd_files(
        tmp_path,
        data=data,
        top_shift=top_shift,
        solver="svd",
        min_obs=4,
    )
    run_program("hypoDD", ["hypoDD.inp"], cwd=tmp_path, timeout=300)
    reloc = io.read_reloc(tmp_path / "hypoDD.reloc")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inputs = io.read_inputs(tmp_path / "hypoDD.inp")
    dropped = [] if data == "ct" else [DataSkippedWarning]
    assert [w.category for w in caught] == dropped
    result = hypodd.relocate(**inputs)
    _iterations_match(result.iterations, tmp_path / "hypoDD.log")
    out = table(result.catalog)
    # The table keeps dt as read and the OTC beside it, so it relocates the
    # same after a round trip through a file (before: dt held DT - OTC).
    path = tmp_path / "dt.parquet"
    sio.write_differential_times(inputs["differential_times"], path)
    again = hypodd.relocate(
        **{**inputs, "differential_times": sio.read_differential_times(path)}
    ).catalog
    assert_same(again, out)
    out = out.set_index(out["event_id"].astype(int)).loc[reloc["id"]]
    assert len(reloc) == len(out) == 12 and out["relocated"].all()
    # The crate on the raw file contents (unknown OTCs included, layer tops
    # as in the file) agrees with both.
    ev = relocate_in_file_frame(tmp_path, kinds)
    for column in ("n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s"):
        np.testing.assert_array_equal(ev[column], out[column].to_numpy())
    h = [
        gps2dist_azimuth(*a)[0]
        for a in zip(
            reloc["latitude"],
            reloc["longitude"],
            out["latitude"],
            out["longitude"],
            strict=True,
        )
    ]
    assert max(h) < 3.0
    np.testing.assert_allclose(out["depth"], reloc["depth"], atol=3.0)
    for column in ("n_cc_p", "n_cc_s", "n_ct_p", "n_ct_s"):
        diff = np.abs(out[column].to_numpy() - reloc[column].to_numpy())
        assert diff.max() <= 3, column
    for kind in ("cc", "ct"):
        assert (reloc[f"n_{kind}_p"].sum() > 0) == (kind in kinds)


@requires_reference("hypodd_examples")
def test_read_the_example_files(tmp_path):
    ex = hypodd_examples() / "example1"
    stations = io.read_stations(ex / "station.dat")
    assert len(stations) > 10 and stations["code"].str.len().max() <= 7
    events = io.read_events(ex / "event.dat")
    assert len(events) > 10 and events["id"].is_unique
    phase_events, picks = io.read_phase(ex / "El16.pha", stations=stations)
    assert set(picks["phase"]) <= {"P", "S"} and len(picks) > 100
    assert picks["event_id"].isin(phase_events["id"]).all()
    ct = io.read_dt_ct(ex / "dt.ct", events=events, stations=stations)
    cc = io.read_dt_cc(ex / "dt.cc", events=events, stations=stations)
    assert len(ct) > 1000 and len(cc) > 1000
    assert ct["id_1"].isin(events["id"]).all()
    assert not cc["origin_time_correction"].isna().all()
    inp = io.read_hypodd_inp(ex / "hypoDD.inp")
    assert inp["data"] == "both" and inp["solver"] == "svd"
    assert inp["files"]["dt_cc"] == "dt.cc" and inp["schedule"].shape == (5, 10)
    p2 = io.read_ph2dt_inp(ex / "ph2dt.inp")
    assert p2["station_file"] == "station.dat" and p2["max_separation"] > 0
    reloc = io.read_reloc(ex / "hypoDD.reloc")
    loc = io.read_reloc(ex / "hypoDD.loc")
    assert len(reloc) and len(loc) and reloc["cluster"].min() >= 1
    res = io.read_res(ex / "hypoDD.res")
    assert set(res["kind"]) <= {1, 2, 3, 4} and len(res) > 100
    # Round trips through the writers.
    for name, read, write, args in (
        ("s.dat", io.read_stations, io.write_stations, (stations,)),
        ("e.dat", io.read_events, io.write_events, (events,)),
    ):
        write(*args, tmp_path / name)
        again = read(tmp_path / name)
        pd.testing.assert_frame_equal(
            again, args[0], check_exact=False, atol=1e-5, rtol=0
        )
    io.write_phase(phase_events, picks, tmp_path / "p.dat")
    e2, p2_ = io.read_phase(tmp_path / "p.dat", stations=stations)
    pd.testing.assert_frame_equal(p2_, picks, check_exact=False, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(e2["id"], phase_events["id"])
    io.write_dt_ct(ct, tmp_path / "dt.ct")
    again = io.read_dt_ct(tmp_path / "dt.ct", events=events, stations=stations)
    pd.testing.assert_frame_equal(again, ct, check_exact=False, atol=1e-6, rtol=0)
    io.write_dt_cc(cc, tmp_path / "dt.cc")
    again = io.read_dt_cc(tmp_path / "dt.cc", events=events, stations=stations)
    pd.testing.assert_frame_equal(again, cc, check_exact=False, atol=1e-6, rtol=0)
    io.write_hypodd_inp(
        inp.pop("files"),
        inp.pop("velocity_model"),
        tmp_path / "h.inp",
        **inp,
    )
    again = io.read_hypodd_inp(tmp_path / "h.inp")
    # (the example's off distance cutoffs, -999 km, are read as inf)
    expected = io.read_hypodd_inp(ex / "hypoDD.inp")["schedule"]
    assert np.isinf(expected[["max_separation_cc", "max_separation_ct"]]).any(axis=None)
    pd.testing.assert_frame_equal(again["schedule"], expected)
    io.write_ph2dt_inp(
        "station.dat",
        "phase.dat",
        tmp_path / "p.inp",
        max_separation=p2["max_separation"],
    )
    assert (
        io.read_ph2dt_inp(tmp_path / "p.inp")["max_separation"] == p2["max_separation"]
    )


def _ph2dt_weights(tmp_path, weights: list[list[float]]) -> dict:
    """
    The dt.ct weight that HypoDD's ph2dt (run as a black box) writes for
    each station of two events whose P picks have the given weights.
    """
    stations = [f"ST{k}" for k in range(len(weights[0]))]
    (tmp_path / "station.dat").write_text(
        "".join(f"{s} {35 + 0.01 * k} -117.0\n" for k, s in enumerate(stations))
    )
    lines = []
    for e, ws in enumerate(weights, start=1):
        lines.append(f"# 2020 1 1 0 0 {10 * e}.0 35.0 -117.0 5.0 1.0 0 0 0 {e}")
        lines += [
            f"{s} {1 + 0.1 * k + 0.01 * e:.4f} {w} P"
            for k, (s, w) in enumerate(zip(stations, ws, strict=True))
        ]
    (tmp_path / "phase.dat").write_text("\n".join(lines) + "\n")
    (tmp_path / "ph2dt.inp").write_text(
        "station.dat\nphase.dat\n1e-5 500 10 10 1 1 100\n"
    )
    run_program("ph2dt", ["ph2dt.inp"], cwd=tmp_path)
    out = {}
    for line in (tmp_path / "dt.ct").read_text().splitlines():
        parts = line.split()
        if parts and parts[0] != "#":
            out[parts[0]] = float(parts[3])
    return out


def test_weights_agree_with_ph2dt(tmp_path):
    """The differential-time weight rule (``tests/core/test_support.py``,
    ``TestDifferentialTimeWeights``) gives ph2dt's dt.ct weights."""
    theirs = _ph2dt_weights(tmp_path, PICK_WEIGHTS)
    dt = catalog_differential_times(weighted_picks_catalog(PICK_WEIGHTS))
    ours = dict(zip(dt["station"], dt["weight"], strict=True))
    assert ours.keys() == theirs.keys()
    for station, weight in theirs.items():
        assert ours[station] == pytest.approx(weight, abs=5e-5), station
