"""The rewrite against the original Hypoinverse
(``seis.test.reference.hypoinverse``).

Both run on the same catalogs through their ObsPy-level APIs. The
reference wrapper writes picks rounded to 0.01 s and reads results from
the archive file (0.01 s, 0.01 minute, 0.01 km, integer degrees), and the
original truncates calculated times to 0.01 s, so the tolerances below are
a few archive units. Near a crossover distance the direct ray and the head
wave arrive within the original's 0.02 km ray tolerance of each other and
either program may pick either branch ("branch flips": takeoff angles on
opposite sides of 90 degrees with equal residuals); they are counted and
bounded instead of compared.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from obspy.geodetics import gps2dist_azimuth
from seis._seis import hypoinverse as _hyp
from shared import make_synthetic, requires_reference

from seis import LayeredModel
from seis.core import channel_table, to_catalog, to_tables
from seis.locate.hypoinverse import io, legacy, locate, origin_table
from seis.test.reference._programs import run_program
from seis.test.reference.hypoinverse import locate as reference

pytestmark = requires_reference("hyp2000")

TOLERANCE = dict(
    horizontal=50.0,  # m
    depth=100.0,  # m
    time=0.015,  # s
    rms=0.011,  # s: archive precision 0.01 s plus truncated times
    gap=2.0,  # degrees: integer azimuths in the original
    error=30.0,  # m, plus 5 % of the size: errors scale with the RMS
    residual=0.025,  # s
    weight=0.01,
    distance=100.0,  # m
    azimuth=1.5,  # degrees: integer in the archive
    takeoff=2.0,  # degrees: integer in the archive
)


@pytest.fixture(scope="module", params=[0.0, 0.05], ids=["exact", "noisy"])
def dataset(request):
    return make_synthetic(
        n_events=12,
        n_stations=20,
        station_radius=60000.0,
        pick_noise=request.param,
        seed=7,
    )


def compare(ours, theirs, tol):
    """Maximum differences per quantity; asserts the matched counts."""
    worst = dict.fromkeys(tol, 0.0)
    flips = compared = 0

    def check(key, value):
        assert math.isfinite(value), key
        worst[key] = max(worst[key], value)

    for a, b in zip(ours, theirs, strict=True):
        o, r = a.preferred_origin(), b.preferred_origin()
        assert o is not None and r is not None
        assert o.method_id.id.endswith("hypoinverse")
        dist = gps2dist_azimuth(o.latitude, o.longitude, r.latitude, r.longitude)[0]
        check("horizontal", dist)
        check("depth", abs(o.depth - r.depth))
        check("time", abs(o.time - r.time))
        check("rms", abs(o.quality.standard_error - r.quality.standard_error))
        check("gap", abs(o.quality.azimuthal_gap - r.quality.azimuthal_gap))
        erh = (
            o.origin_uncertainty.horizontal_uncertainty,
            r.origin_uncertainty.horizontal_uncertainty,
        )
        erz = (o.depth_errors.uncertainty, r.depth_errors.uncertainty)
        for x, y in (erh, erz):
            # (None on both sides: a held depth has no uncertainty.)
            assert (x is None) == (y is None)
            if x is not None:
                check("error", max(abs(x - y) - 0.05 * y, 0.0))
        mine = {str(x.pick_id): x for x in o.arrivals}
        assert len(mine) == len(r.arrivals)
        for y in r.arrivals:
            x = mine[str(y.pick_id)]
            compared += 1
            assert x.phase == y.phase
            assert y.time_residual is not None
            check("residual", abs(x.time_residual - y.time_residual))
            check("weight", abs(x.time_weight - y.time_weight))
            check("distance", abs(x.distance - y.distance) * 111190.0)
            check("azimuth", abs((x.azimuth - y.azimuth + 180) % 360 - 180))
            dt = abs(x.takeoff_angle - y.takeoff_angle)
            straddle = (x.takeoff_angle - 90) * (y.takeoff_angle - 90) < 0
            if (
                dt > tol["takeoff"]
                and straddle
                and abs(x.time_residual - y.time_residual) < 0.02
            ):
                flips += 1
            else:
                check("takeoff", dt)
    return worst, flips, compared


def elevated(dataset, elevation: float) -> pd.DataFrame:
    """The dataset's channels at ``elevation`` (m)."""
    rows = [
        dict(
            network=net.code,
            station=sta.code,
            location="",
            channel=cha.code,
            latitude=sta.latitude,
            longitude=sta.longitude,
            elevation=elevation,
        )
        for net in dataset.inventory
        for sta in net
        for cha in sta
    ]
    return pd.DataFrame(rows)


#: Catalog settings of the compared runs, with the station elevation (m).
CASES = {
    "catalog_trial": ({}, 0.0),
    "no_catalog_trial": ({"start_from": "station"}, 0.0),
    # Catalog depths below sea level become trial model depths with the
    # datum (stations at 400 m); the reference writes the trials to the
    # terminators so that the original holds them fixed.
    "fixed_catalog_depth": ({"fix_depth": True}, 400.0),
    # A given depth counts for every event, at its catalog epicentre.
    "given_depth": ({"trial_depth": 8000.0}, 0.0),
}


@pytest.fixture(scope="module")
def oracle(dataset):
    """The original's results on ``dataset``, run once per case. The cache
    lives as long as the dataset: one keyed by ``id(dataset)`` outlived
    it, and the noisy dataset, allocated where the exact one had been,
    got the exact one's results (whose pick ids it does not have)."""
    runs = {}

    def run(case):
        if case not in runs:
            options, elevation = CASES[case]
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                runs[case] = reference(
                    dataset.catalog,
                    elevated(dataset, elevation),
                    dataset.model,
                    **options,
                )
        return runs[case]

    return run


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("ours", [locate, legacy.locate], ids=["default", "legacy"])
def test_matches_reference(dataset, oracle, case, ours):
    options, elevation = CASES[case]
    theirs = oracle(case)
    if elevation and ours is locate:  # (which puts a model below sea level)
        ours = locate_below_ground
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        located = ours(
            dataset.catalog, elevated(dataset, elevation), dataset.model, **options
        ).catalog
    # Legacy mode has the original's integer azimuths (gap as in PORTING.md).
    tol = dict(TOLERANCE, gap=1.0) if ours is legacy.locate else dict(TOLERANCE)
    if options.get("fix_depth"):
        # Catalog depths are 2000 m off the truth: residuals are large and
        # weights lie on the residual taper, where 0.01 s of residual moves
        # a weight by up to 0.05 (as tests/differential.rs fixed cases).
        tol["weight"] = 0.12
    worst, flips, compared = compare(located, theirs, tol)
    assert compared == 12 * 40
    bad = {k: v for k, v in worst.items() if v > tol[k]}
    assert not bad, (bad, worst)
    assert flips <= 0.02 * compared, flips
    if options.get("fix_depth"):
        for event, a, b in zip(dataset.catalog, located, theirs, strict=True):
            depth = event.preferred_origin().depth
            for out in (a, b):
                origin = out.preferred_origin()
                assert origin.depth == pytest.approx(depth, abs=10.0)
        for out in (located, theirs):
            assert set(origin_table(out)["remark"]) == {"-"}


def locate_below_ground(catalog, stations, model, **options):
    """`locate` with the depths of the ``model`` below the stations, as Hypoinverse
    has them: below the depth datum, which is the same for all events."""
    found = locate(catalog, stations, model, **options).catalog
    [datum] = origin_table(found).query("preferred")["depth_datum"].unique()
    layers = model.to_frame()
    layers["depth_min"] -= datum
    return locate(catalog, stations, layers, **options)


def test_a_model_below_sea_level_matches_the_reference_from_the_datum(
    dataset, tmp_path
):
    """`locate` finds what the original does in the layers from the stations
    down, whether the model starts at their height, above them or below; and so
    in those of a CRH file, given by its path, which begin at sea level."""
    m = dataset.model.to_frame()
    stations = elevated(dataset, 400.0)
    depth = m["depth_min"].to_numpy() - 400.0
    level = LayeredModel(depth_min=depth, vp=m["vp"], vs=m["vs"])
    above = LayeredModel(
        depth_min=np.r_[-2000.0, depth],
        vp=np.r_[3000.0, m["vp"]],
        vs=np.r_[1700.0, m["vs"]],
    )
    under = level.replace(depth_min=np.r_[1000.0, depth[1:]])
    file = tmp_path / "from_sea_level.crh"
    io.write_crh(level.replace(depth_min=np.r_[0.0, depth[1:]]), file)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = reference(dataset.catalog, stations, level)
        found = [
            locate(dataset.catalog, stations, x).catalog for x in (level, above, under)
        ]
        found += [locate(dataset.catalog, stations, file, vp_vs_ratio=1.75).catalog]
    for ours in found:
        table = origin_table(ours).query("preferred")
        assert (table["depth_datum"] == 400.0).all()
        worst, flips, compared = compare(ours, theirs, TOLERANCE)
        assert compared == 12 * 40
        bad = {k: v for k, v in worst.items() if v > TOLERANCE[k]}
        assert not bad, (bad, worst)
        assert flips <= 0.02 * compared, flips


# Remarks and quality letters. The archive the reference wrapper reads has
# the program remark but no quality letter, so these runs also write the
# comma-delimited summary (H71 4: the quality letter and remark after the
# errors, then the event number) and compare both letters with the
# port's `origin_table` columns, exactly, in both modes. The cases are
# runs whose locations match the original's (test_matches_reference):
# letters near their criteria's limits (RMS 0.30 s, say) or on events
# where the two take different paths (sparse, noisy data) can differ, as
# the locations do. Together they give A to D and the remarks " ", "#"
# and "-"; "X" and "O" need hypocenter fix codes, which locate() never
# sets.

#: Each case: dataset (None: the module's), catalog settings of both
#: programs, location settings (the port's, reference commands), and
#: what the original must print, so that the comparison is not vacuous.
LETTER_CASES = {
    "free": (None, {}, {}, [], {"A", "B"}, {" "}),
    "fixed_depth": (None, {"fix_depth": True}, {}, [], {"B", "C"}, {"-"}),
    "few_iterations": (
        None,
        {"start_from": "station"},
        {"itrlim": 5},
        ["CON 5 0.04 0.001"],
        {"A", "B"},
        {" ", "#"},
    ),
    "sparse": (
        dict(
            n_stations=5, station_radius=200000.0, event_radius=5000.0, pick_noise=0.6
        ),
        {},
        {},
        [],
        {"B", "C", "D"},
        {" "},
    ),
}


def printed_letters(path) -> dict[int, tuple[str, str]]:
    """Event number: (quality, remark) of a comma-delimited summary file."""
    out = {}
    for line in path.read_text().splitlines():
        fields = line.split(",")
        if len(fields) > 15 and fields[15].strip().isdigit():
            out[int(fields[15])] = (fields[14][0], fields[14][1])
    return out


@pytest.mark.parametrize("case", list(LETTER_CASES))
@pytest.mark.parametrize("ours", [locate, legacy.locate], ids=["default", "legacy"])
def test_remark_and_quality_match_the_printed_ones(dataset, case, ours, tmp_path):
    data, both, settings, commands, qualities, remarks = LETTER_CASES[case]
    if data is not None:
        dataset = make_synthetic(n_events=12, seed=1, **data)
    # Both programs get the model's velocities to 10 m/s, as the reference's
    # CRH files had them before it wrote three decimals. On the noisy
    # dataset's velocities to 1 m/s, the original reaches the fifth
    # iteration of event 3 of few_iterations after a step of 0.0409 km, just
    # above the 0.04 km of CON, and goes on to a sixth (remark "#", past the
    # limit), while the port's step is below 0.04 km (remark " "): a near
    # tie of the convergence test, not a difference of the letters' rules.
    model = LayeredModel(**dataset.model.to_frame().round(-1))
    # The wrapper's H71 terminator format: 1 with trials on the terminators.
    on_terminator = both.get("fix_depth", False) or "start_from" in both
    terminator = 1 if on_terminator else 3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = reference(
            dataset.catalog,
            dataset.inventory,
            model,
            commands=[f"H71 4 {terminator} 3", *commands],
            workdir=tmp_path,
            **both,
        )
        located = ours(
            dataset.catalog, dataset.inventory, model, **both, settings=settings
        ).catalog
    printed = printed_letters(tmp_path / "seis.sum")
    number = {str(e.resource_id): i + 1 for i, e in enumerate(dataset.catalog)}

    def letters(table, column):
        rows = table.query("preferred")
        return {
            number[e]: x for e, x in zip(rows["event_id"], rows[column], strict=True)
        }

    table = origin_table(located)
    assert len(printed) == 12
    assert letters(table, "quality") == {k: q for k, (q, _) in printed.items()}
    assert letters(table, "remark") == {k: r for k, (_, r) in printed.items()}
    # The wrapper's remark is the archive's, the same letter.
    assert letters(origin_table(theirs), "remark") == letters(table, "remark")
    assert {q for q, _ in printed.values()} == qualities
    assert {r for _, r in printed.values()} == remarks


# Pick order. Hypoinverse reads each event's phase cards (one per channel,
# with its P and S) in file order, and two of its rules depend on that
# order: the reference minute of the six-minute window (the first card's,
# taken from its P if it has one) and the trial station when the earliest
# weighted P times tie (the last of them). The port orders each event's
# picks as the cards the reference wrapper writes (one per channel, in the
# order the channels first appear in the catalog), so it follows the same
# order the way the original does (codex reviews, 2026-12-14).


@pytest.fixture(scope="module")
def one_event():
    return make_synthetic(n_events=1, seed=5, pick_noise=0.03)


def solution(cat):
    """(latitude, longitude, depth and depth datum in m) or None."""
    o = origin_table(cat).query("preferred")
    if o.empty:
        return None
    (row,) = o.itertuples()
    return row.latitude, row.longitude, row.depth, row.depth_datum


def assert_close(ours, theirs):
    assert (ours is None) == (theirs is None), (ours, theirs)
    if ours is None:
        return
    dist = gps2dist_azimuth(ours[0], ours[1], theirs[0], theirs[1])[0]
    assert dist <= TOLERANCE["horizontal"], (ours, theirs)


#: As Hypoinverse, whose layers hang from the stations at the place found.
LAYERS_FROM_THE_STATIONS = {"default": locate_below_ground, "legacy": legacy.locate}


def located_both(cat, dataset, stations=None, locate=locate, **kw):
    stations = dataset.inventory if stations is None else stations
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = locate(
            cat, stations, dataset.model, **kw.get("port", {}), **kw["both"]
        ).catalog
        theirs = reference(
            cat, stations, dataset.model, **kw.get("ref", {}), **kw["both"]
        )
    return solution(ours), solution(theirs)


def test_reference_minute_is_the_first_cards(one_event):
    # S000's picks (P on HHZ, S on HHE: two cards) 900 s late: listed last,
    # the window anchored on the first card leaves them out and the event
    # is located; listed first, they anchor the window and every other
    # pick is left out.
    results = []
    for late_first in (False, True):
        cat = to_catalog(one_event.catalog)
        picks = cat[0].picks
        late = [p for p in picks if p.waveform_id.station_code == "S000"]
        for p in late:
            p.time += 900
        rest = [p for p in picks if p not in late]
        cat[0].picks = late + rest if late_first else rest + late
        ours, theirs = located_both(cat, one_event, both=dict(start_from="station"))
        assert_close(ours, theirs)
        results.append(ours)
    assert results[0] is not None and results[1] is None


def test_trial_station_is_the_last_of_equal_earliest_p(one_event):
    # S013 and S014 have the same, earliest, P time: the trial starts below
    # the one listed last. Without iterations the location is the trial's.
    results = []
    for s014_first in (True, False):
        cat = to_catalog(one_event.catalog)
        picks = cat[0].picks
        p = {x.waveform_id.station_code: x for x in picks if x.phase_hint == "P"}
        p["S014"].time = p["S013"].time
        pair = [p["S014"], p["S013"]] if s014_first else [p["S013"], p["S014"]]
        cat[0].picks = pair + [x for x in picks if x not in pair]
        ours, theirs = located_both(
            cat,
            one_event,
            both=dict(start_from="station"),
            port=dict(settings={"itrlim": 0}),
            ref=dict(commands=["CON 0 0.04 0.001"]),
        )
        assert_close(ours, theirs)
        assert abs(ours[2] - theirs[2]) <= TOLERANCE["depth"]
        results.append(ours)
    moved = gps2dist_azimuth(*results[0][:2], *results[1][:2])[0]
    assert moved > 300.0, moved


@pytest.mark.parametrize(
    "late", [900.0, 1100.0, "999.99", "1000.00"], ids=lambda x: f"late{x}"
)
@pytest.mark.parametrize("s_first", [True, False], ids=["s_first", "p_first"])
def test_reference_minute_is_the_p_of_the_first_card(one_event, late, s_first):
    # S000's S on its P's channel, late: the card's minute is the P's, so
    # listing the S first does not anchor the window on it. 900 s late the
    # S stays on the P's card (and in the window); 1100 s late it does not
    # fit the card's seconds and is a card of its own, out of the window.
    # Text values put the S that many seconds after the P's minute: the
    # last centisecond of the card's field, and one beyond.
    cat = to_catalog(one_event.catalog)
    picks = cat[0].picks
    (s,) = (
        p for p in picks if p.waveform_id.station_code == "S000" and p.phase_hint == "S"
    )
    (p0,) = (
        p for p in picks if p.waveform_id.station_code == "S000" and p.phase_hint == "P"
    )
    s.waveform_id.channel_code = "HHZ"
    minute = p0.time - p0.time.second - p0.time.microsecond / 1e6
    if isinstance(late, str):
        s.time = minute + float(late)
    else:
        s.time += late
    on_card = s.time - minute < 999.995
    rest = [p for p in picks if p is not s]
    cat[0].picks = [s, *rest] if s_first else [*rest, s]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = locate(
            cat, one_event.inventory, one_event.model, start_from="station"
        ).catalog
        theirs = reference(
            cat, one_event.inventory, one_event.model, start_from="station"
        )
    assert_close(solution(ours), solution(theirs))
    arrivals = [
        {str(a.pick_id) for a in out[0].preferred_origin().arrivals}
        for out in (ours, theirs)
    ]
    assert arrivals[0] == arrivals[1]
    assert (str(s.resource_id) in arrivals[0]) == on_card
    assert len(arrivals[0]) == len(picks) - (not on_card)


@pytest.mark.parametrize("ours", ["default", "legacy"])
def test_datum_matches_the_reference(one_event, ours):
    # The depth datum at the same location, computed by each program: the
    # mean elevation of the five closest sites. One channel per site at
    # distinct distances and elevations, so that ties play no part (at
    # equal distance the port takes the first listed channel, the original
    # what its heapsort leaves first: PORTING.md).
    cat = to_catalog(one_event.catalog)
    for p in cat[0].picks:
        p.waveform_id.channel_code = "HHZ"
    rows = [
        dict(
            network=net.code,
            station=sta.code,
            location="",
            channel="HHZ",
            latitude=sta.latitude,
            longitude=sta.longitude,
            elevation=100.0 + 137.0 * i,
        )
        for net in one_event.inventory
        for i, sta in enumerate(net)
    ]
    stations = pd.DataFrame(rows)
    ours, theirs = located_both(
        cat,
        one_event,
        stations,
        LAYERS_FROM_THE_STATIONS[ours],
        both={},
        port=dict(settings={"itrlim": 0}),
        ref=dict(commands=["CON 0 0.04 0.001"]),
    )
    assert_close(ours, theirs)
    datum = [x[3] for x in (ours, theirs)]
    dist = sorted(
        (gps2dist_azimuth(ours[0], ours[1], r["latitude"], r["longitude"])[0], i)
        for i, r in enumerate(rows)
    )
    assert dist[4][0] + 500.0 < dist[5][0]  # m: the five closest are clear
    expected = sum(rows[i]["elevation"] for _, i in dist[:5]) / 5
    assert abs(datum[0] - expected) <= 0.5, (datum, expected)
    assert abs(datum[1] - expected) <= 0.5, (datum, expected)


def test_a_datum_too_deep_for_the_archive_is_not_given(dataset):
    """Hypoinverse writes ``****`` for a datum below -999 m: the events are
    located all the same, and the datum is NaN."""
    stations = channel_table(dataset.inventory).assign(elevation=-1500.0)
    out = reference(dataset.catalog, stations, dataset.model)
    table = origin_table(out).query("preferred")
    assert len(table) == 12 and table["depth_datum"].isna().all()


@pytest.mark.parametrize("ours", ["default", "legacy"])
def test_buried_and_moved_receivers_match_the_reference(one_event, ours):
    # Sensors buried 300 m at every other station and an earlier epoch of
    # every channel 0.5 degree away, listed first: both programs are given
    # the sensors' elevations in the picks' epoch (finding 5 and 11), and
    # the datum is the mean of the five closest sensors.
    cat = to_catalog(one_event.catalog)
    for p in cat[0].picks:
        p.waveform_id.channel_code = "HHZ"
    rows = [
        dict(
            network=net.code,
            station=sta.code,
            location="",
            channel="HHZ",
            latitude=sta.latitude,
            longitude=sta.longitude,
            elevation=400.0 + 137.0 * i,
            depth=300.0 * (i % 2),
        )
        for net in one_event.inventory
        for i, sta in enumerate(net)
    ]
    now = pd.DataFrame(rows).assign(time_min=pd.Timestamp("2000-01-01"))
    before = now.assign(
        latitude=now["latitude"] + 0.5, time_min=pd.NaT, time_max=now["time_min"]
    )
    stations = pd.concat([before, now], ignore_index=True)
    ours, theirs = located_both(
        cat,
        one_event,
        stations,
        LAYERS_FROM_THE_STATIONS[ours],
        both={},
        port=dict(settings={"itrlim": 0}),
        ref=dict(commands=["CON 0 0.04 0.001"]),
    )
    assert_close(ours, theirs)
    dist = sorted(
        (gps2dist_azimuth(ours[0], ours[1], r["latitude"], r["longitude"])[0], i)
        for i, r in enumerate(rows)
    )
    assert dist[4][0] + 500.0 < dist[5][0]  # m: the five closest are clear
    expected = sum(rows[i]["elevation"] - rows[i]["depth"] for _, i in dist[:5]) / 5
    assert abs(ours[3] - expected) <= 0.5, (ours[3], expected)
    assert abs(theirs[3] - expected) <= 0.5, (theirs[3], expected)


def test_reference_arrivals_keep_the_catalog_order(one_event):
    # hyp2000 writes its phase lines in its own order; the wrapper's
    # arrivals follow the catalog's picks, as the port's do.
    cat = to_catalog(one_event.catalog)
    cat[0].picks.reverse()
    out = reference(cat, one_event.inventory, one_event.model)
    arrivals = [str(a.pick_id) for a in out[0].preferred_origin().arrivals]
    listed = [str(p.resource_id) for p in cat[0].picks]
    assert len(arrivals) == len(listed)
    assert arrivals == listed


def test_crh_files_match_the_original_run_on_them(dataset, tmp_path):
    """The CRH files the original read (its P and S models), given to
    ``legacy.locate`` as paths, give the original's locations: the path reads the
    same layers Hypoinverse does (three decimals below 10, else two; the S
    file's own tops), within the tolerances of the archive's precision."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        theirs = reference(
            dataset.catalog, dataset.inventory, dataset.model, workdir=tmp_path
        )
        ours = legacy.locate(
            dataset.catalog,
            dataset.inventory,
            tmp_path / "seis_p.crh",
            s_velocity_model=tmp_path / "seis_s.crh",
        ).catalog
    worst, flips, compared = compare(ours, theirs, TOLERANCE)
    assert compared == 12 * 40
    bad = {k: v for k, v in worst.items() if v > TOLERANCE[k]}
    assert not bad, (bad, worst)
    assert flips <= 0.02 * compared, flips


def test_station_delays_match_the_reference(dataset):
    """Picks made late by station delays (equal for P and S, as the
    original applies a station's P delay to its S readings), located with
    those delays, give the original's locations, residuals and arrival
    delays."""
    stations = sorted(
        {p.waveform_id.station_code for e in dataset.catalog for p in e.picks}
    )
    by_station = {s: round(0.1 * (k % 7) - 0.3, 2) for k, s in enumerate(stations)}
    delays = [(s, ph, d) for s, d in by_station.items() for ph in ("P", "S")]
    late = to_catalog(dataset.catalog)
    for event in late:
        for pick in event.picks:
            pick.time += by_station[pick.waveform_id.station_code]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        theirs = reference(late, dataset.inventory, dataset.model, delays=delays)
        ours = locate(late, dataset.inventory, dataset.model, delays=delays).catalog
        plain = locate(late, dataset.inventory, dataset.model).catalog
    worst, flips, compared = compare(ours, theirs, TOLERANCE)
    assert compared == 12 * 40
    bad = {k: v for k, v in worst.items() if v > TOLERANCE[k]}
    assert not bad, (bad, worst)
    assert flips <= 0.02 * compared, flips
    # Without the delays the late picks move the locations far beyond the
    # tolerances.
    moved = max(
        abs(a.preferred_origin().depth - b.preferred_origin().depth)
        for a, b in zip(ours, plain, strict=True)
    )
    assert moved > 5 * TOLERANCE["depth"], moved
    for a, b in zip(ours, theirs, strict=True):
        mine = {
            str(x.pick_id): x.time_correction for x in a.preferred_origin().arrivals
        }
        for y in b.preferred_origin().arrivals:
            assert mine[str(y.pick_id)] == y.time_correction


def test_reference_refuses_what_the_original_cannot_run(dataset):
    """Delays the station file cannot hold, unequal P and S delays of a
    station, and CRH models of more than the 20 layers the original reads
    (it ignores the rest without a word)."""
    with pytest.raises(ValueError, match=r"holds delays of -9\.99 to 99\.99 s"):
        reference(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            delays=[("S000", "P", -10.0), ("S000", "S", -10.0)],
        )
    with pytest.raises(ValueError, match="applies a station's P delay"):
        reference(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            delays=[("S000", "P", 0.1)],
        )
    depth = np.arange(21) * 1000.0
    vp, vs = 5000.0 + depth / 10, 2900.0 + depth / 20
    model = LayeredModel(depth_min=depth, vp=vp, vs=vs)
    with pytest.raises(ValueError, match="at most 20 CRH layers"):
        reference(dataset.catalog, dataset.inventory, model)


def run_on_files(folder, changes: dict[str, str]) -> dict:
    """The archive that Hypoinverse writes from the exported files with the
    commands of the guide, some lines of them (``changes``) others."""
    guide = Path(__file__).parents[2] / "docs" / "user_guide" / "hypoinverse.qmd"
    commands = re.search(r"```text\n(200 T.*?)```", guide.read_text("utf-8"), re.S)[1]
    for line, other in changes.items():
        assert line + "\n" in commands
        commands = commands.replace(line + "\n", other + "\n")
    (folder / "my.hyp").write_text(commands)
    (folder / "my.arc").unlink(missing_ok=True)
    run_program("hyp2000", cwd=folder, stdin="@my.hyp\n", timeout=120)
    return io.read_archive(folder / "my.arc")


def relief(dataset) -> pd.DataFrame:
    """The dataset's channels, higher in the north: up to 2000 m."""
    table = channel_table(dataset.inventory)
    lat = table["latitude"]
    up = (lat - lat.min()) / (lat.max() - lat.min())
    return table.assign(elevation=np.round(2000.0 * up))


def write_files(folder, catalog, stations, model) -> None:
    io.write_stations(stations, folder / "my.sta")
    io.write_archive(catalog, stations, folder / "my.phs")
    for wave in "PS":
        io.write_crh(model, folder / f"my_{wave}.crh", phase=wave)


@pytest.mark.parametrize("without", ["none", "stations", "picks", "delays"])
def test_the_original_locates_from_the_exported_files(dataset, tmp_path, without):
    """Hypoinverse, run on the files of the writers with the commands of the
    guide, uses every pick and gives the locations of `legacy.locate`, also
    where the stations or the picks have no channel codes."""
    catalog, stations = to_tables(dataset.catalog), relief(dataset)
    delays, changes = None, {}
    assert (catalog.picks["channel"] != "").all() and (stations["channel"] != "").all()
    if without == "stations":
        stations = stations.drop(columns=["channel", "location"])
    elif without == "picks":
        blank = catalog.picks.assign(channel="", location="")
        catalog = catalog.replace(picks=blank)
    elif without == "delays":
        codes = stations["station"].unique()[:6]
        delays = [(c, p, 0.02 * k) for k, c in enumerate(codes) for p in "PS"]
        io.write_delays(delays, stations, tmp_path / "my.del")
        changes = {"STA 'my.sta'": "STA 'my.sta'\nDEL 1 'my.del'"}
    write_files(tmp_path, catalog, stations, dataset.model)
    theirs = run_on_files(tmp_path, changes)
    ours = legacy.locate(catalog, stations, dataset.model, delays=delays).catalog
    table = origin_table(ours).query("preferred")
    assert len(table) == 12
    assert theirs["header_event_id"].tolist() == list(range(1, 13))
    n_read = theirs["has_p"].sum() + theirs["has_s"].sum()
    arrivals = ours.arrivals[ours.arrivals["origin_id"].isin(table["resource_id"])]
    assert n_read == len(catalog.picks) == len(arrivals)
    assert theirs["header_n_weighted"].tolist() == table["used_phase_count"].tolist()
    np.testing.assert_allclose(theirs["header_datum"], table["depth_datum"], atol=0.5)
    # The files round times to 0.01 s and velocities to 1 m/s: a poor depth
    # moves by more than 100 m, a third of its uncertainty.
    near = np.abs(theirs["header_depth"] - table["model_depth"].to_numpy())
    assert (near < 0.5 * table["depth_uncertainty"]).all()
    for name, atol in (("latitude", 5e-4), ("longitude", 6e-4)):
        np.testing.assert_allclose(theirs[f"header_{name}"], table[name], atol=atol)
    # From the same files both programs give the same.
    file = tmp_path / "my.del" if without == "delays" else None
    *inputs, late = io.read_inputs(
        tmp_path / "my.sta", tmp_path / "my.phs", delays=file
    ).values()
    crh = [tmp_path / f"my_{wave}.crh" for wave in "PS"]
    same = legacy.locate(*inputs, crh[0], s_velocity_model=crh[1], delays=late).catalog
    same = origin_table(same).query("preferred")
    assert len(same) == 12
    for name in ("latitude", "longitude"):
        got = theirs[f"header_{name}"]
        np.testing.assert_allclose(got, same[name], atol=TOLERANCE["horizontal"] / 9e4)
    got = theirs["header_depth"]
    np.testing.assert_allclose(got, same["model_depth"], atol=TOLERANCE["depth"])


@pytest.mark.parametrize("elevation", [0.0, 700.0])
@pytest.mark.parametrize(("geo", "kind"), [("F", "M"), ("T", "G")])
def test_archives_of_the_original_hold_their_depths(
    dataset, tmp_path, elevation, geo, kind
):
    """`read_inputs` gives the depths below sea level of an archive that
    Hypoinverse wrote, below the top of the model or below sea level, and
    `locate` holds them there; also with stations of other elevations."""
    stations = channel_table(dataset.inventory).assign(elevation=elevation)
    write_files(tmp_path, dataset.catalog, stations, dataset.model)
    theirs = run_on_files(tmp_path, {"MIN 4": f"MIN 4\nGEO {geo} -120"})
    assert theirs["header_depth_type"].tolist() == [kind] * 12
    assert theirs["header_datum"].tolist() == [elevation] * 12
    want = theirs["header_depth"] - (elevation if kind == "M" else 0.0)
    np.testing.assert_allclose(want, theirs["header_geoid_depth"], atol=1e-6)
    io.write_stations(stations.assign(elevation=300.0), tmp_path / "other.sta")
    for file in ("my.sta", "other.sta"):
        read, table, _ = io.read_inputs(tmp_path / file, tmp_path / "my.arc").values()
        np.testing.assert_allclose(read.origins["depth"], want, atol=1e-6)
        held = legacy.locate(read, table, dataset.model, fix_depth=True).catalog
        held = origin_table(held).query("preferred")
        assert len(held) == 12
        np.testing.assert_allclose(held["depth"], want, atol=0.6)  # (the datum's 1 m)


def test_the_original_counts_stations_of_code_4_for_the_datum(dataset, tmp_path):
    """And so do the writer, whose trials it converts back, and the reader."""
    stations = channel_table(dataset.inventory).assign(elevation=0.0)
    codes = stations["station"].unique()
    high = stations["station"].isin(codes[::2])
    stations.loc[high, "elevation"] = 1500.0
    catalog = to_tables(dataset.catalog)
    poor = catalog.picks["station"].isin(stations["station"][high])
    picks = catalog.picks.assign(uncertainty=np.where(poor, 0.5, 0.01))
    write_files(tmp_path, catalog.replace(picks=picks), stations, dataset.model)
    theirs = run_on_files(tmp_path, {"MIN 4": "MIN 4\nGEO F -120"})
    code = np.where(theirs["has_p"], theirs["p_weight_code"], 0)
    assert (code == 4).sum() > 0
    assert (theirs["header_datum"] > 0.0).sum() > 6
    # The same places as trials, whose datum the reader finds itself.
    trials = theirs | {
        name: theirs[f"header_{name.removeprefix('terminator_')}"]
        for name in ("terminator_latitude", "terminator_longitude", "terminator_depth")
    }
    (tmp_path / "again.phs").write_text(_hyp.write_archive(trials))
    read, _, _ = io.read_inputs(tmp_path / "my.sta", tmp_path / "again.phs").values()
    got = theirs["header_depth"] - read.origins["depth"].to_numpy()
    assert len(got) == 12
    # (as in the original, the elevation of the top is rounded to 1 m)
    np.testing.assert_allclose(got, theirs["header_datum"], atol=0.5)


def test_trials_of_terminators_hold_at_their_model_depth(dataset, tmp_path):
    """A terminator's trial, at another epicentre than the location, is
    converted there: `locate` holds it at the depth below the top of the
    model at which Hypoinverse holds it."""
    stations = relief(dataset)
    write_files(tmp_path, dataset.catalog, stations, dataset.model)
    phases = io.read_archive(tmp_path / "my.phs")
    time = pd.to_datetime(phases["header_minute"], unit="s")
    south = stations["latitude"].min()
    trials = phases | {
        "has_terminator": np.ones(12, dtype=bool),
        "terminator_hour": time.hour.to_numpy(dtype=np.int64),
        "terminator_minute": time.minute.to_numpy(dtype=np.int64),
        "terminator_seconds": phases["header_seconds"],
        "terminator_latitude": np.full(12, np.round(south, 2)),
        "terminator_longitude": phases["header_longitude"],
        "terminator_depth": np.full(12, 6000.0),
        "terminator_event_id": phases["header_event_id"],
    }
    (tmp_path / "my.phs").write_text(_hyp.write_archive(trials))
    changes = {"H71 1 3 3": "H71 1 1 3", "ZTR 5": "ZTR 5 T"}
    theirs = run_on_files(tmp_path, changes)
    assert theirs["terminator_depth"].tolist() == [6000.0] * 12
    assert theirs["header_depth"].tolist() == [6000.0] * 12
    read, table, _ = io.read_inputs(tmp_path / "my.sta", tmp_path / "my.arc").values()
    held = legacy.locate(read, table, dataset.model, fix_depth=True).catalog
    held = origin_table(held).query("preferred")
    assert len(held) == 12
    # (as in the original, the elevation of the top is rounded to 1 m)
    np.testing.assert_allclose(held["model_depth"], 6000.0, atol=0.5)
    exact = origin_table(locate(read, table, dataset.model, fix_depth=True).catalog)
    exact = exact.query("preferred")
    assert len(exact) == 12
    np.testing.assert_allclose(exact["model_depth"], 6000.0, atol=1e-6)
    # the top of the model is elsewhere at the epicentres
    assert (np.abs(held["depth"] - read.origins["depth"].to_numpy()) > 100.0).any()
    for name, atol in (("latitude", 5e-4), ("longitude", 6e-4)):
        np.testing.assert_allclose(theirs[f"header_{name}"], held[name], atol=atol)
