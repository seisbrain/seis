"""The ObsPy-level HASH API against synthetic truth."""

from __future__ import annotations

import copy
import re
import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from hash_helpers import (
    add_arrivals,
    engine_calls,
    preferred,
    shifted,
    sp_ratios,
    true_origins,
)
from obspy import Catalog
from obspy.core.event import Comment, Event, Origin, ResourceIdentifier
from obspy.geodetics import gps2dist_azimuth
from shared import Unreadable, make_synthetic, rotation

from seis.core import _pydantic as sc
from seis.core import tables as T
from seis.core import to_catalog
from seis.core.stations import channel_table
from seis.core.tables import EventTables, stream_ids, to_tables
from seis.core.traveltime import first_arrival
from seis.core.velocity import layered_model, layered_to_grid, old_form
from seis.examples import radiation
from seis.source import double_couple_tensor
from seis.source.hash import focal_mechanisms, legacy
from seis.source.hash._catalog import MISSING_RAY_HINT, collect
from seis.source.hash.core import (
    STATUS,
    _failure,
    _ring_notes,
    engine,
    takeoff_table,
)
from seis.warnings import (
    AdjustedWarning,
    DataSkippedWarning,
    EventSkippedWarning,
    FitFailedWarning,
    MissingStationWarning,
    PoorFitWarning,
    SeisWarning,
)

MECHANISM = (30.0, 60.0, 90.0)
#: Largest rotation (degrees) of a recovered mechanism from the truth: the
#: grid spacing is 5 degrees and the perturbed rays (2 degrees in azimuth
#: and 3 in takeoff angle, or 1000 m in depth) widen the acceptable set.
#: The original's own spread on these events, over 20 random realizations
#: (its global random stream moved on by copies of the events before
#: them): the worst event is up to 16.6 degrees off with takeoff tables,
#: 13.9 with given rays, 16.2 with S/P ratios and 18.5 with two models;
#: seis over seeds 0-19: 15.8, 14.0, 17.5 and 18.4. So 20 is the original's
#: noise, not a looser fit (15 failed for seis and the original alike).
MAX_ROTATION = 20.0


def synthetic(**kw):
    """Events at their true hypocenters, so that rays are exact."""
    kw = dict(n_events=4, n_stations=32, mechanism=MECHANISM) | kw
    return true_origins(make_synthetic(**kw))


@pytest.fixture(scope="module")
def dataset():
    return synthetic()


@pytest.fixture(scope="module")
def with_arrivals():
    return add_arrivals(synthetic())


def check_catalog(cat, original, max_rotation, max_misfit=0.1):
    assert cat is not original
    assert all(len(ev.focal_mechanisms) == 0 for ev in original)
    for event in cat:
        assert event.focal_mechanisms
        fm = event.preferred_focal_mechanism()
        assert fm is event.focal_mechanisms[0]
        assert rotation(preferred(event), MECHANISM) < max_rotation
        np2 = fm.nodal_planes.nodal_plane_2
        assert rotation(preferred(event), (np2.strike, np2.dip, np2.rake)) < 1e-4
        # (polarities cannot tell which one is the fault)
        assert fm.nodal_planes.preferred_plane is None
        assert fm.method_id.id == "smi:local/seis/method/hash"
        assert fm.creation_info.author == "seis/hash"
        assert fm.triggering_origin_id == event.preferred_origin().resource_id
        assert fm.comments[0].text.startswith("HASH quality ")
        assert "solution 1 of" in fm.comments[0].text
        assert 0 <= fm.misfit <= max_misfit
        assert fm.station_polarity_count >= 20
        assert 0 <= fm.azimuthal_gap <= 90


def mechanisms(cat):
    """
    Every focal mechanism's planes and comment, per event, of an ObsPy or
    pydantic catalog or of event tables.
    """
    if isinstance(cat, EventTables):
        fms = cat.focal_mechanisms
        return [
            [
                (
                    (r.strike_1, r.dip_1, r.rake_1),
                    r.misfit,
                    r.station_distribution_ratio,
                    r.comments[0],
                )
                for r in fms[fms.event_id == eid].itertuples()
            ]
            for eid in cat.events.event_id
        ]
    return [
        [
            (
                preferred_planes(fm),
                fm.misfit,
                fm.station_distribution_ratio,
                fm.comments[0].text,
            )
            for fm in ev.focal_mechanisms
        ]
        for ev in cat.events
    ]


def preferred_planes(fm):
    np1 = fm.nodal_planes.nodal_plane_1
    return np1.strike, np1.dip, np1.rake


def comment_value(event, name):
    text = event.preferred_focal_mechanism().comments[0].text
    return re.search(rf"{name} ([-\d.]+)", text).group(1)


def test_tables_recover_the_true_mechanism(dataset):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat = focal_mechanisms(dataset.catalog, dataset.inventory, dataset.model)
    check_catalog(cat, dataset.catalog, MAX_ROTATION)


def _axis_vector(azimuth, plunge):
    """Unit (north, east, down) vector of an axis (degrees)."""
    az, pl = np.radians(azimuth), np.radians(plunge)
    return np.array([np.cos(pl) * np.cos(az), np.cos(pl) * np.sin(az), np.sin(pl)])


def test_mechanisms_have_axes_and_grades(dataset):
    """The P, T and N axes of each solution are the eigenvectors of its
    moment tensor (largest T, smallest P)."""
    tables = focal_mechanisms(
        to_tables(dataset.catalog), dataset.inventory, dataset.model
    )
    fms = tables.focal_mechanisms
    assert len(fms) and fms[["t_azimuth", "p_plunge", "n_azimuth"]].notna().all().all()
    assert fms["preferred_plane"].isna().all()
    for r in fms.itertuples():
        st, dp, rk = np.radians([r.strike_1, r.dip_1, r.rake_1])
        normal = np.array(
            [-np.sin(dp) * np.sin(st), np.sin(dp) * np.cos(st), -np.cos(dp)]
        )
        slip = np.array(
            [
                np.cos(rk) * np.cos(st) + np.cos(dp) * np.sin(rk) * np.sin(st),
                np.cos(rk) * np.sin(st) - np.cos(dp) * np.sin(rk) * np.cos(st),
                -np.sin(rk) * np.sin(dp),
            ]
        )
        _, vectors = np.linalg.eigh(np.outer(normal, slip) + np.outer(slip, normal))
        for axis, k in (("p", 0), ("n", 1), ("t", 2)):
            got = _axis_vector(
                getattr(r, f"{axis}_azimuth"), getattr(r, f"{axis}_plunge")
            )
            assert abs(got @ vectors[:, k]) == pytest.approx(1.0, abs=1e-9)
            assert 0.0 <= getattr(r, f"{axis}_plunge") <= 90.0
        assert np.isnan([r.t_length, r.p_length, r.n_length]).all()


def test_mechanism_catalogs_are_valid_quakeml(dataset, tmp_path):
    """QuakeML's principal axes need a length, which HASH's double couples
    lack: the axes are seis's own fields, not ``principal_axes``, so the
    QuakeML validates and reads back with the axes and grades."""
    cat = focal_mechanisms(dataset.catalog, dataset.inventory, dataset.model)
    want = focal_mechanisms(
        to_tables(dataset.catalog), dataset.inventory, dataset.model
    ).focal_mechanisms
    fm = cat[0].preferred_focal_mechanism()
    assert fm.principal_axes is None
    assert fm.extra.t_plunge.value == want["t_plunge"].iloc[0]
    assert fm.extra.quality.value == want["quality"].iloc[0]
    assert want["sp_misfit"].isna().all()  # no ratios
    path = tmp_path / "hash.xml"
    cat.write(str(path), format="QUAKEML", validate=True)
    names = ["t_azimuth", "t_plunge", "p_azimuth", "p_plunge", "n_azimuth"]
    names += ["n_plunge", "quality", "probability", "n_acceptable"]
    for kind in (cat, obspy.read_events(str(path))):
        got = to_tables(kind).focal_mechanisms
        pd.testing.assert_frame_equal(got[names], want[names])


def test_given_rays_recover_the_true_mechanism(with_arrivals):
    # The arrival angles are exact: small uncertainties.
    cat = focal_mechanisms(with_arrivals.catalog, settings={"sazi": 2.0, "sthe": 3.0})
    check_catalog(cat, with_arrivals.catalog, MAX_ROTATION)


def test_two_models_are_cycled_through_the_trials(dataset):
    """
    A second model with another top layer changes the trials it is used in
    (the even ones), so the result differs from either model alone and
    still finds the mechanism. (Scaling every velocity would not do:
    takeoff angles depend only on velocity ratios.)
    """
    vp = np.array([4800.0, 6000.0, 6800.0, 8000.0])
    slow = layered_model([0.0, 3000.0, 15000.0, 30000.0], vp, vp / 1.75)
    kw = dict(n_trials=10, seed=1)
    one = focal_mechanisms(dataset.catalog, dataset.inventory, dataset.model, **kw)
    two = focal_mechanisms(
        dataset.catalog, dataset.inventory, [dataset.model, slow], **kw
    )
    alone = focal_mechanisms(dataset.catalog, dataset.inventory, slow, **kw)
    # (the wrong model's trials misfit a few more of the 32 polarities: the
    # event 18.4 degrees off, misfit 0.109, misfits 25% of the polarities
    # on the true rays; the original's event 18.5 degrees off in one of 20
    # realizations misfits 22%. The original's own misfit is not comparable:
    # its weights come from the wrong mechanism, PORTING.md item 1.)
    check_catalog(two, dataset.catalog, MAX_ROTATION, max_misfit=0.15)
    assert mechanisms(two) != mechanisms(one)
    assert mechanisms(two) != mechanisms(alone)
    # The first trial uses the first model: with one trial only the order
    # of the models matters.
    first = dict(n_trials=1)
    a = focal_mechanisms(
        dataset.catalog, dataset.inventory, [dataset.model, slow], **first
    )
    b = focal_mechanisms(dataset.catalog, dataset.inventory, dataset.model, **first)
    assert [m[0] for m in mechanisms(a)] == [m[0] for m in mechanisms(b)]


def test_model_depths_are_below_sea_level(dataset):
    """
    Model depths and origin depths are both measured below sea level: a
    model, stations and sources that are all 2000 m higher are the same problem,
    and give the same mechanisms.
    """
    high = shifted(dataset.model, -2000.0)
    stations = channel_table(dataset.inventory).assign(elevation=2000.0)
    raised = to_catalog(dataset.catalog)
    for event in raised:
        event.preferred_origin().depth -= 2000.0
    kw = dict(n_trials=4, seed=2)
    a = focal_mechanisms(dataset.catalog, dataset.inventory, dataset.model, **kw)
    b = focal_mechanisms(raised, stations, high, **kw)
    assert [m[0][0] for m in mechanisms(a)] == [m[0][0] for m in mechanisms(b)]
    # The tables follow the model: they start at its surface.
    table = takeoff_table(old_form(high), 98e3, 300e3)
    assert table.depths[0] == -2000.0
    np.testing.assert_array_equal(
        table.angles, takeoff_table(old_form(dataset.model), 100e3, 300e3).angles
    )


@pytest.mark.parametrize("height", [2000.0, -1500.0])
def test_rays_end_at_the_mean_height_of_the_stations(dataset, height):
    """
    In rock of one velocity the rays are straight lines to the stations, wherever
    the model begins. Stations beyond ``max_station_distance`` do not count, nor
    does a borehole: the sensor does. Without elevations, and in `legacy`, the
    rays end at the top of the model.
    """
    (event,) = catalog = dataset.catalog[:1]
    origin = event.preferred_origin()
    table = channel_table(dataset.inventory)
    away = np.array(
        [
            gps2dist_azimuth(origin.latitude, origin.longitude, *place)[0]
            for place in zip(table["latitude"], table["longitude"], strict=True)
        ]
    )
    relief = np.where(table["station"].str[-1].isin(list("02468")), 300.0, -300.0)
    relief[away > 25e3] = 5000.0
    relief -= relief[away <= 25e3].mean()
    known = table.assign(elevation=height + relief + 100.0, depth=100.0)

    def check(run, stations, top, end):
        """The takeoff angles are those of straight lines up to depth ``end``."""
        with engine_calls() as calls, warnings.catch_warnings():
            warnings.simplefilter("error")
            run(
                catalog,
                stations,
                layered_model([top], [6000.0], [3500.0]),
                n_trials=1,
                max_station_distance=25e3,
                max_takeoff_gap=90.0,
                max_azimuthal_gap=180.0,
            )
        ((given, out),) = calls
        distance = given["distance"].to_numpy()[out["used_observation"]]
        assert len(distance) >= 8 and distance.max() <= 25e3
        up = np.degrees(np.arctan2(distance, origin.depth - end))
        np.testing.assert_allclose(out["used_takeoff"], 180.0 - up, atol=0.5)

    for top in (-3000.0, 0.0, 3000.0):
        check(focal_mechanisms, known, top, -height)
        check(focal_mechanisms, known.assign(elevation=np.nan), top, top)
        check(legacy.focal_mechanisms, known, top, top)


def test_far_stations_and_depth_errors_in_metres():
    """
    Arrival distances are in degrees and converted to m before
    ``max_station_distance``; origin depth uncertainties are in metres.
    """
    ds = add_arrivals(synthetic(n_events=2, n_stations=40, station_radius=240000.0))
    origin = ds.catalog[0].preferred_origin()
    within = sum(
        gps2dist_azimuth(origin.latitude, origin.longitude, s.latitude, s.longitude)[0]
        <= 120_000.0
        for s in ds.inventory[0]
    )
    assert 5 < within < 35
    ds.catalog = to_catalog(ds.catalog)
    for event in ds.catalog:
        event.preferred_origin().depth_errors.uncertainty = 3000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gaps = dict(max_azimuthal_gap=180.0, max_takeoff_gap=90.0)
        given = focal_mechanisms(ds.catalog, n_trials=4, **gaps)
        tables = focal_mechanisms(
            ds.catalog, ds.inventory, ds.model, n_trials=8, **gaps
        )
    for cat in (given, tables):
        assert cat[0].preferred_focal_mechanism().station_polarity_count == within
    # All stations within a larger max_station_distance; the tables then reach it.
    wide = focal_mechanisms(
        ds.catalog,
        ds.inventory,
        ds.model,
        n_trials=2,
        max_station_distance=400000.0,
        **gaps,
    )
    assert wide[0].preferred_focal_mechanism().station_polarity_count == 40


def test_no_distance_limit_reaches_the_farthest_station():
    """With ``max_station_distance=inf`` the tables reach the stations beyond
    their default reach (300 km)."""
    ds = synthetic(n_events=1, n_stations=20, station_radius=350000.0)
    cat = focal_mechanisms(
        ds.catalog,
        ds.inventory,
        ds.model,
        n_trials=2,
        max_station_distance=np.inf,
        max_azimuthal_gap=180.0,
        max_takeoff_gap=90.0,
    )
    assert cat[0].preferred_focal_mechanism().station_polarity_count == 20


def test_picks_use_the_coordinates_of_their_channel(dataset):
    """
    A pick's location and channel codes select its coordinates. A decoy
    channel elsewhere, listed first at each station and so the station-level
    fallback, is not used.
    """
    true = channel_table(dataset.inventory)
    true = true[true.channel == "HHZ"]
    assert set(true.location) == {""}
    decoy = true.assign(location="00", channel="HHN", latitude=true.latitude + 0.3)
    kw = dict(n_trials=4, seed=2)
    want = mechanisms(focal_mechanisms(dataset.catalog, true, dataset.model, **kw))
    both = pd.concat([decoy, true])
    got = focal_mechanisms(dataset.catalog, both, dataset.model, **kw)
    assert mechanisms(got) == want
    # The decoy coordinates change the results, so the check above has teeth.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FitFailedWarning)
        moved = focal_mechanisms(dataset.catalog, decoy, dataset.model, **kw)
    assert mechanisms(moved) != want


def test_sp_ratios(dataset):
    ratios = sp_ratios(dataset, double_couple_tensor(*MECHANISM, 1.0))
    cat = focal_mechanisms(
        dataset.catalog, dataset.inventory, dataset.model, sp_ratios=ratios
    )
    # Off by up to 18 degrees over several seeds (the original: 13).
    check_catalog(cat, dataset.catalog, 20.0)
    text = cat[0].preferred_focal_mechanism().comments[0].text
    assert re.search(r"S/P ratios \d+$", text)
    misfit = to_tables(cat).focal_mechanisms.query("preferred")["sp_misfit"].iloc[0]
    assert 0 < misfit < 1
    # Ratios that are not positive finite numbers, or of unknown stations, are
    # left out, each kind with one warning.
    eid = str(dataset.catalog[0].resource_id)
    junk = pd.DataFrame(
        {
            "event_id": [eid] * 6,
            "network": ["XX"] * 6,
            "station": ["S000", "S001", "S002", "S003", "NOPE", "GONE"],
            "sp_ratio": [-1.0, 0.0, np.nan, np.inf, 2.0, 3.0],
        }
    )
    with pytest.warns(SeisWarning) as record:
        cat = focal_mechanisms(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            sp_ratios=junk,
            n_trials=2,
        )
    assert len(record) == 2
    assert one_warning(record, DataSkippedWarning) == (
        f"4 S/P ratio(s) not positive finite numbers left out: {eid} XX.S000 (-1.0), "
        f"{eid} XX.S001 (0.0), {eid} XX.S002 (nan), {eid} XX.S003 (inf)"
    )
    assert one_warning(record, MissingStationWarning) == (
        "2 observation(s) at stations without coordinates left out: XX.NOPE, XX.GONE"
    )
    assert "S/P" not in cat[0].preferred_focal_mechanism().comments[0].text
    with pytest.raises(ValueError, match="sp_ratios: there is no column sp_ratio"):
        focal_mechanisms(dataset.catalog, sp_ratios=junk.drop(columns="sp_ratio"))


def test_wrong_sp_ratios_warn():
    """P/S for S/P, or the logarithm, can give grade A to wrong mechanisms;
    right ratios with the scatter that ``qbadfac`` assumes do not warn."""
    ds = true_origins(make_synthetic(n_events=8, n_stations=30, seed=3))
    ratios = sp_ratios(ds, double_couple_tensor(*MECHANISM, 1.0))
    ratios["sp_ratio"] *= 4.9  # HASH's $(v_P / v_S)^3$
    args = (ds.catalog, ds.inventory, ds.model)
    for noise in (0.15, 0.3, 0.5):
        scatter = np.random.default_rng(1).normal(0.0, noise, len(ratios))
        right = ratios.assign(sp_ratio=ratios.sp_ratio * 10**scatter)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            focal_mechanisms(*args, sp_ratios=right, settings={"qbadfac": noise})
    for wrong in (1 / ratios.sp_ratio, np.log10(ratios.sp_ratio).clip(lower=1e-3)):
        with pytest.warns(PoorFitWarning, match="misfit their mechanism") as got:
            focal_mechanisms(*args, sp_ratios=ratios.assign(sp_ratio=wrong))
        assert len(got) == 1
        assert int(str(got[0].message).split()[0]) >= 6


def test_the_misfit_of_ratios_in_legacy_says_nothing_of_them():
    """HASH v1.2's is that of another mechanism: right ratios do not warn."""
    ds = true_origins(make_synthetic(n_events=1, n_stations=30, seed=3))
    ratios = sp_ratios(ds, double_couple_tensor(*MECHANISM, 1.0))
    ratios["sp_ratio"] *= 4.9
    kw = dict(sp_ratios=ratios, settings={"qbadfac": 0.15}, n_trials=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat = legacy.focal_mechanisms(ds.catalog, ds.inventory, ds.model, **kw)
    found = to_tables(cat).focal_mechanisms.query("preferred").iloc[0]
    assert "S/P ratios 26" in found["comments"][-1]
    assert found["sp_misfit"] == pytest.approx(0.5, abs=0.005)


@pytest.mark.parametrize("dtype", ["Float64", "double[pyarrow]", object])
def test_missing_ratios_of_nullable_types_are_skipped(dtype):
    """As NaN is: with a warning, and the others stay."""
    ds = true_origins(make_synthetic(n_events=1, n_stations=30, seed=3))
    plain = sp_ratios(ds, double_couple_tensor(*MECHANISM, 1.0))
    plain["sp_ratio"] *= 4.9
    nullable = plain.astype({"sp_ratio": dtype})
    plain.loc[3, "sp_ratio"], nullable.loc[3, "sp_ratio"] = np.nan, pd.NA
    found = []
    for table in (plain, nullable):
        with pytest.warns(DataSkippedWarning, match=r"^1 S/P ratio.*XX\.S005"):
            cat = focal_mechanisms(
                ds.catalog, ds.inventory, ds.model, sp_ratios=table, n_trials=2
            )
        found.append(mechanisms(cat))
    assert found[0] == found[1] and found[0][0]
    table["sp_ratio"] = pd.to_timedelta(1.0, unit="s")
    with pytest.raises(ValueError, match=r"sp_ratios\.sp_ratio: must be numbers"):
        focal_mechanisms(ds.catalog, ds.inventory, ds.model, sp_ratios=table)


def test_polarities_at_unknown_stations_warn(dataset):
    """
    With velocity models, polarities at stations missing from ``stations``
    are left out with one MissingStationWarning, counting the picks.
    """
    stations = channel_table(dataset.inventory)
    gone = stations["station"].isin(["S000", "S001"])
    n_picks = sum(
        p.waveform_id.station_code in ("S000", "S001")
        for event in dataset.catalog[:2]
        for p in event.picks
        if p.phase_hint == "P" and p.polarity in ("positive", "negative")
    )
    assert n_picks >= 2
    with pytest.warns(MissingStationWarning) as record:
        out = focal_mechanisms(
            dataset.catalog[:2], stations[~gone], dataset.model, n_trials=2
        )
    assert len(record) == 1 and issubclass(record[0].category, MissingStationWarning)
    assert str(record[0].message) == (
        f"{n_picks} observation(s) at stations without coordinates left out: "
        "XX.S000, XX.S001"
    )
    assert all(ev.focal_mechanisms for ev in out)


def test_sp_ratios_with_given_rays(with_arrivals):
    ratios = sp_ratios(with_arrivals, double_couple_tensor(*MECHANISM, 1.0))
    cat = focal_mechanisms(
        with_arrivals.catalog,
        sp_ratios=ratios,
        settings={"sazi": 2.0, "sthe": 3.0},
    )
    check_catalog(cat, with_arrivals.catalog, MAX_ROTATION)


def test_sp_ratios_keep_the_rays_of_undecidable_picks(with_arrivals):
    """
    An S/P ratio takes the ray of its station's P arrival whatever that
    pick's polarity, and emergent polarities are not used with ratios.
    """
    cat = to_catalog(with_arrivals.catalog)[:1]
    event = cat[0]
    ratios = sp_ratios(with_arrivals, double_couple_tensor(*MECHANISM, 1.0))
    ratios = ratios[ratios.event_id == str(event.resource_id)]
    p_picks = [p for p in event.picks if p.phase_hint == "P"]
    for pick in p_picks[:6]:
        pick.polarity = "undecidable"
    for pick in p_picks[6:10]:
        pick.onset = "emergent"
    out = focal_mechanisms(cat, sp_ratios=ratios, n_trials=1)[0]
    assert int(comment_value(out, "S/P ratios")) == len(ratios)
    fm = out.preferred_focal_mechanism()
    assert fm.station_polarity_count == len(p_picks) - 10
    # Without ratios the emergent polarities are used, at half weight.
    gaps = dict(max_azimuthal_gap=180.0, max_takeoff_gap=90.0)
    plain = focal_mechanisms(cat, n_trials=1, **gaps)[0].preferred_focal_mechanism()
    assert plain.station_polarity_count == len(p_picks) - 6


def test_emergent_polarities_weigh_half():
    """
    One wrong polarity among correct ones: emergent, it weighs half as
    much in the misfit fraction (GET_MISF) as impulsive.
    """
    rng = np.random.default_rng(4)
    n = 30
    az, takeoff = rng.uniform(0, 360, n), rng.uniform(10, 170, n)
    tensor = double_couple_tensor(*MECHANISM, 1.0)
    pol = np.array(
        [
            1 if radiation(tensor, a, t)[0] > 0 else -1
            for a, t in zip(az, takeoff, strict=True)
        ]
    )
    pol[0] = -pol[0]
    kw = dict(
        azimuth=az,
        distance=np.full(n, 10e3),
        polarity=pol,
        offsets=[0, n],
        takeoff=takeoff,
        azimuth_sigma=np.zeros(n),
        takeoff_sigma=np.zeros(n),
        n_trials=1,
    )
    impulsive = np.ones(n, bool)
    emergent = impulsive.copy()
    emergent[0] = False
    a = engine(impulsive=impulsive, **kw)
    b = engine(impulsive=emergent, **kw)
    assert (a["strike"][0], a["dip"][0], a["rake"][0]) == (
        b["strike"][0],
        b["dip"][0],
        b["rake"][0],
    )
    m = a["misfit_fraction"][0]
    assert m > 0
    assert b["misfit_fraction"][0] == pytest.approx(0.5 * m / (1 - 0.5 * m))


def test_missing_onset_and_distance(with_arrivals):
    """
    A P pick without an onset counts as impulsive; an arrival without a
    distance counts as 0 m, so max_station_distance never leaves it out.
    """
    base = to_catalog(with_arrivals.catalog)[:2]
    kw = dict(n_trials=4, seed=1)
    ratios = sp_ratios(with_arrivals, double_couple_tensor(*MECHANISM, 1.0))
    ratios = ratios[ratios["event_id"].isin([str(e.resource_id) for e in base])]
    both = {}
    for onset in (None, "emergent", "questionable", "impulsive"):
        cat = base.copy()
        for event in cat:
            for pick in event.picks:
                pick.onset = onset
        # With S/P ratios emergent polarities are not used.
        with engine_calls() as calls:
            with_sp = focal_mechanisms(cat, sp_ratios=ratios, **kw)
        ((inputs, _),) = calls
        assert set(inputs["impulsive"][inputs["polarity"] != 0]) == {
            onset in (None, "impulsive")
        }
        counts = [e.preferred_focal_mechanism().station_polarity_count for e in with_sp]
        both[onset] = mechanisms(with_sp)
        if onset in (None, "impulsive"):
            assert all(counts), counts
        else:
            assert not any(counts), (onset, counts)
    assert both[None] == both["impulsive"] != both["emergent"]
    # Distances: none within 1000 m, unless missing.
    with pytest.warns(FitFailedWarning, match="and none with one"):
        far = focal_mechanisms(base, max_station_distance=1000.0, **kw)
    assert not any(ev.focal_mechanisms for ev in far)
    cat = base.copy()
    for event in cat:
        for arrival in event.preferred_origin().arrivals:
            arrival.distance = None
    near = focal_mechanisms(cat, max_station_distance=1000.0, **kw)
    assert mechanisms(near) == mechanisms(focal_mechanisms(base, **kw))


def test_depth_uncertainty_defaults_to_1000_m(dataset):
    """HASH's 1 km."""
    cat = to_catalog(dataset.catalog)[:2]
    for event in cat:
        event.preferred_origin().depth_errors.uncertainty = None
    args = (cat, dataset.inventory, dataset.model)
    kw = dict(n_trials=8, seed=2)
    want = mechanisms(focal_mechanisms(*args, **kw))
    assert mechanisms(focal_mechanisms(*args, depth_uncertainty=1000.0, **kw)) == want
    assert mechanisms(focal_mechanisms(*args, depth_uncertainty=3000.0, **kw)) != want


def test_a_given_uncertainty_counts_for_all(dataset, with_arrivals):
    """Also where the arrivals and origins have their own, which count
    without it."""
    cat = to_catalog(with_arrivals.catalog)[:2]
    for event in cat:
        for arrival in event.preferred_origin().arrivals:
            arrival.takeoff_angle_errors.uncertainty = 1.0
    own = focal_mechanisms(cat, n_trials=8)
    given = focal_mechanisms(cat, settings={"sthe": 40.0}, n_trials=8)
    plain = to_catalog(with_arrivals.catalog)[:2]
    for event in plain:
        for arrival in event.preferred_origin().arrivals:
            arrival.takeoff_angle_errors.uncertainty = None
    one = focal_mechanisms(plain, settings={"sthe": 1.0}, n_trials=8)
    forty = focal_mechanisms(plain, settings={"sthe": 40.0}, n_trials=8)
    assert mechanisms(own) == mechanisms(one)
    assert mechanisms(given) == mechanisms(forty) != mechanisms(own)
    cat = to_catalog(dataset.catalog)[:2]
    for event, error in zip(cat, (300.0, None), strict=True):
        event.preferred_origin().depth_errors.uncertainty = error
    args = (cat, dataset.inventory, dataset.model)
    for error, sigma in ((None, [300.0, 1000.0]), (5000.0, [5000.0] * 2)):
        with engine_calls() as calls:
            focal_mechanisms(*args, depth_uncertainty=error, n_trials=2)
        ((inputs, _),) = calls
        assert inputs["depth_sigma"].tolist() == sigma
    own, given = (
        mechanisms(focal_mechanisms(*args, depth_uncertainty=error, n_trials=8))
        for error in (None, 5000.0)
    )
    assert all(own) and all(given) and own != given


def test_nan_uncertainties_are_missing(dataset, with_arrivals):
    """A NaN uncertainty means missing: the default replaces it, as None."""
    nan, unset = (
        to_catalog(with_arrivals.catalog)[:2],
        to_catalog(with_arrivals.catalog)[:2],
    )
    for cat, value in [(nan, float("nan")), (unset, None)]:
        for event in cat:
            for arrival in event.preferred_origin().arrivals:
                arrival.takeoff_angle_errors.uncertainty = value
    kw = dict(n_trials=8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        want = mechanisms(focal_mechanisms(unset, **kw))
        assert all(want) and mechanisms(focal_mechanisms(nan, **kw)) == want
    # The origin's depth uncertainty, with tables.
    nan, unset = to_catalog(dataset.catalog)[:2], to_catalog(dataset.catalog)[:2]
    for cat, value in [(nan, float("nan")), (unset, None)]:
        for event in cat:
            event.preferred_origin().depth_errors.uncertainty = value
    args = (dataset.inventory, dataset.model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        want = mechanisms(focal_mechanisms(unset, *args, **kw))
        assert all(want) and mechanisms(focal_mechanisms(nan, *args, **kw)) == want


def test_an_infinite_uncertainty_is_an_error(dataset, with_arrivals):
    cat = to_catalog(with_arrivals.catalog)[:2]
    origin = cat[0].preferred_origin()
    origin.arrivals[0].takeoff_angle_errors.uncertainty = float("inf")
    origin.depth_errors.uncertainty = float("inf")
    with pytest.raises(ValueError, match=r"takeoff_angle_uncertainty: .* got inf at"):
        focal_mechanisms(cat)
    with pytest.raises(ValueError, match=r"depth_uncertainty: .*, got inf of event"):
        focal_mechanisms(cat, dataset.inventory, dataset.model)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_a_given_uncertainty_must_be_above_0(dataset, value):
    cat = Unreadable()
    for args, kw, name in (
        (
            (dataset.inventory, dataset.model),
            dict(depth_uncertainty=value),
            "depth_uncertainty",
        ),
        ((), dict(settings={"sazi": value}), "settings: sazi"),
        ((), dict(settings={"sthe": value}), "settings: sthe"),
    ):
        with pytest.raises(ValueError, match=f"^{name}: must be .*positive"):
            focal_mechanisms(cat, *args, **kw)


def test_an_uncertainty_of_0_is_not_known(dataset, with_arrivals):
    """The default takes its place, as it does that of a missing one."""
    cats = [to_catalog(with_arrivals.catalog)[:2] for _ in range(2)]
    for cat, value in zip(cats, (0.0, None), strict=True):
        for event in cat:
            event.preferred_origin().depth_errors.uncertainty = value
            for arrival in event.preferred_origin().arrivals:
                arrival.takeoff_angle_errors.uncertainty = value
    for args in ((), (dataset.inventory, dataset.model)):
        zero, none = (mechanisms(focal_mechanisms(c, *args, n_trials=4)) for c in cats)
        assert zero == none and all(none)


def test_a_wrong_value_of_an_observation_is_an_error(dataset, with_arrivals):
    """Whether HASH uses it or not, in the units of the catalog."""
    tables = to_tables(to_catalog(with_arrivals.catalog)[:2])
    arrivals = tables.arrivals
    first = int(np.flatnonzero(arrivals["phase"] == "P")[0])
    pick = tables.picks.set_index("resource_id").loc[arrivals["pick_id"][first]]
    end = rf" at XX\.{pick.station} of event {re.escape(pick.event_id)}$"

    def wrong(name, value):
        given = arrivals.copy()
        given.loc[first, name] = value
        return tables.replace(arrivals=given)

    for name, value, rule in (
        ("takeoff_angle", -10.0, "must be from 0 to 180, got -10"),
        ("takeoff_angle", 181.0, "must be from 0 to 180, got 181"),
        ("takeoff_angle_uncertainty", -2.0, "must be positive, or missing .* got -2"),
        ("azimuth", np.inf, "must be finite, got inf"),
        ("distance", -1.0, "must not be negative, got -1"),
    ):
        with pytest.raises(ValueError, match=rf"^arrivals\.{name}: {rule}.*{end}"):
            focal_mechanisms(wrong(name, value))
    bad = wrong("takeoff_angle", -10.0)
    undecided = bad.picks
    undecided.loc[
        undecided["resource_id"] == arrivals["pick_id"][first], "polarity"
    ] = ""
    far = bad.arrivals
    far.loc[first, "distance"] = 100.0
    for unused in (bad.replace(picks=undecided), bad.replace(arrivals=far)):
        with pytest.raises(ValueError, match="got -10"):
            focal_mechanisms(unused)
    # not read where one is given for all
    given = wrong("takeoff_angle_uncertainty", -2.0)
    assert all(mechanisms(focal_mechanisms(given, settings={"sthe": 5.0}, n_trials=2)))
    origins = tables.origins
    origins.loc[1, "depth_uncertainty"] = -5.0
    bad = tables.replace(origins=origins)
    args = (dataset.inventory, dataset.model)
    end = re.escape(tables.events["event_id"][1])
    match = rf"^origins\.depth_uncertainty: must be positive.*, got -5 of event {end}$"
    with pytest.raises(ValueError, match=match):
        focal_mechanisms(bad, *args)
    assert all(mechanisms(focal_mechanisms(bad, *args, depth_uncertainty=1e3)))


def test_no_mechanism_without_an_observation(dataset):
    """However few are asked for, and with every gap allowed."""
    cat = to_catalog(dataset.catalog)[:2]
    far = cat[0].preferred_origin()
    far.longitude += 30.0
    kw = dict(min_picks=0, max_azimuthal_gap=360.0, max_takeoff_gap=180.0, n_trials=2)
    for ratios in (None, sp_ratios(dataset, double_couple_tensor(*MECHANISM, 1.0))):
        out = focal_mechanisms(
            cat, dataset.inventory, dataset.model, sp_ratios=ratios, **kw
        )
        assert not out[0].focal_mechanisms and out[1].focal_mechanisms
        assert out[0].comments[-1].text == (
            "HASH: no mechanism in this run (F: too few observations, none "
            "within max_station_distance=120000 m)"
        )


def test_an_event_without_ratios_is_as_if_none_were_given(dataset):
    """The ratios of other events, or an empty table, change nothing."""
    t = to_tables(dataset.catalog)
    onset = np.where(np.arange(len(t.picks)) % 4 == 0, "emergent", "impulsive")
    t = t.replace(picks=t.picks.assign(onset=onset))
    args = (t, dataset.inventory, dataset.model)
    ratios = sp_ratios(dataset, double_couple_tensor(*MECHANISM, 1.0))
    ratios["sp_ratio"] *= 4.9
    first = ratios[ratios["event_id"] == t.events["event_id"][0]]
    for run in (focal_mechanisms, legacy.focal_mechanisms):
        plain = mechanisms(run(*args, n_trials=4))
        some = mechanisms(run(*args, sp_ratios=first, n_trials=4))
        none = mechanisms(run(*args, sp_ratios=first[:0], n_trials=4))
        assert some[0] != plain[0]
        same = run is focal_mechanisms
        assert all(some) and all(plain) and all(none)
        assert (some[1:] == plain[1:]) == (none == plain) == same


def test_shallow_events_in_a_half_space(dataset):
    """The rays of a source near the top go nearly level: HASH v1.2 has none
    for the top of its tables, and so loses the event."""
    cat = to_catalog(dataset.catalog)[:2]
    for event in cat:
        event.preferred_origin().depth = 1000.0
    rock = layered_model([0.0], [6000.0], [3500.0])
    for run in (focal_mechanisms, legacy.focal_mechanisms):
        out = run(cat, dataset.inventory, rock, max_takeoff_gap=90.0, n_trials=10)
        assert [bool(event.focal_mechanisms) for event in out] == [True, True]


@pytest.mark.parametrize("kind", [to_catalog, to_tables, T.to_pydantic])
def test_a_run_replaces_the_comments_of_the_last(dataset, kind):
    cat = to_catalog(dataset.catalog)[:3]
    cat[2].origins, cat[2].comments = [], [Comment(text="my own")]
    cat = kind(cat)

    def run(cat, **kw):
        with pytest.warns(SeisWarning):
            return focal_mechanisms(
                cat, dataset.inventory, dataset.model, n_trials=2, **kw
            )

    def texts(cat):
        return [list(c) for c in to_tables(cat).events["comments"]]

    begin = "HASH: no mechanism in this run "
    lost = f"{begin}(no origin)"
    few = [
        f"{begin}(F: too few observations, {{}} of min_picks {n} "
        "within max_station_distance=120000 m)"
        for n in (99, 98)
    ]
    solved = run(cat)
    assert texts(solved) == [[], [], ["my own", lost]]
    # (the mechanisms of the first run stay)
    for n in (99, 98):
        failed = run(solved, min_picks=n)
        first, second, third = texts(failed)
        assert third == ["my own", lost]
        for (text,) in (first, second):
            assert re.fullmatch(
                few[99 - n]
                .format("X")
                .replace("X", r"\d+")
                .replace("(", r"\(")
                .replace(")", r"\)"),
                text,
            )
        assert len(mechanisms(failed)[0]) == len(mechanisms(solved)[0])
        solved = run(failed)
        assert texts(solved) == [[], [], ["my own", lost]]


def test_a_gap_just_above_the_limit_is_seen():
    out = engine(**legacy_gap_event())
    out["azimuthal_gap"] = np.array([90.04])
    options = dict(max_azimuthal_gap=90.0, max_takeoff_gap=60.0)
    assert "azimuthal gap 90.04 deg (max_azimuthal_gap 90)" in _failure(out, 0, options)


def test_a_run_without_a_usable_polarity_is_an_error(with_arrivals):
    cat = to_catalog(with_arrivals.catalog)[:2]
    models = (with_arrivals.inventory, with_arrivals.model)
    stations = channel_table(with_arrivals.inventory).assign(network="YY")
    with pytest.raises(ValueError, match=r"^stations: .* and no others: XX.S000"):
        focal_mechanisms(cat, stations, with_arrivals.model)
    ratios = sp_ratios(with_arrivals, double_couple_tensor(*MECHANISM, 1.0))
    for event in cat:
        for pick in event.picks:
            pick.polarity = "undecidable"
    for args in (models, ()):
        with pytest.raises(ValueError, match=r"^catalog: no P pick has the polarity"):
            focal_mechanisms(cat, *args)
    # S/P ratios are observations too.
    out = focal_mechanisms(cat, sp_ratios=ratios, n_trials=2)
    assert out[0].preferred_focal_mechanism().station_polarity_count == 0
    bare = to_catalog(with_arrivals.catalog)[:2]
    for event in bare:
        event.preferred_origin().arrivals = []
    with pytest.raises(ValueError, match=r"^catalog: none of .* has an arrival") as err:
        focal_mechanisms(bare)
    assert str(err.value).endswith(MISSING_RAY_HINT)


def test_events_without_a_resource_id_get_their_own_streams(dataset):
    """
    Events read without a resource id get content ids, so each has its own
    random stream, which does not depend on the other events.
    """
    cat = to_catalog(dataset.catalog)[:3]
    for event in cat:
        event.resource_id = None
    inputs = collect(cat, dataset.inventory, True, sp_ratios=None)
    streams = inputs.events["random_stream"].tolist()
    assert len(set(streams)) == 3
    args = (dataset.inventory, dataset.model)
    full = mechanisms(focal_mechanisms(cat, *args, n_trials=6))
    assert all(full)
    assert mechanisms(focal_mechanisms(cat[1:], *args, n_trials=6)) == full[1:]


def test_stream_does_not_depend_on_resource_ids(dataset):
    """
    Random event ids (ObsPy's `Event()`, Octo's associations) leave each
    event's random stream, and so its mechanism, as they were.
    """
    cat = to_catalog(dataset.catalog)[:3]
    renamed = cat.copy()
    for event in renamed:
        event.resource_id = ResourceIdentifier()
    streams = [stream_ids(to_tables(c)).tolist() for c in (cat, renamed)]
    assert streams[0] == streams[1]
    args = (dataset.inventory, dataset.model)
    first = mechanisms(focal_mechanisms(cat, *args, n_trials=6))
    assert all(first)
    assert mechanisms(focal_mechanisms(renamed, *args, n_trials=6)) == first


def test_repeated_pick_ids_keep_the_first(dataset):
    """
    :func:`seis.core.tables.to_tables` keeps the first of picks that repeat
    a resource id, with the shared duplicate warning, so the event gets the
    mechanism it has without the repeat.
    """
    args = (dataset.inventory, dataset.model)
    want = mechanisms(focal_mechanisms(dataset.catalog[:2], *args, n_trials=6))
    cat = to_catalog(dataset.catalog)[:2]
    cat[0].picks.append(cat[0].picks[0].copy())
    with pytest.warns(DataSkippedWarning, match="repeat a resource id") as rec:
        out = focal_mechanisms(cat, *args, n_trials=6)
    assert {w.category for w in rec} == {DataSkippedWarning}  # nothing else
    assert all(want) and mechanisms(out) == want


def test_results_do_not_depend_on_other_events(dataset):
    kw = dict(n_trials=6, seed=3)
    full = focal_mechanisms(dataset.catalog, dataset.inventory, dataset.model, **kw)
    # Any subset or order of the catalog gives each event the same result.
    part = focal_mechanisms(
        dataset.catalog[2:3], dataset.inventory, dataset.model, **kw
    )
    assert mechanisms(part) == mechanisms(full)[2:3]
    backwards = Catalog(events=list(reversed(dataset.catalog.events)))
    rev = focal_mechanisms(backwards, dataset.inventory, dataset.model, **kw)
    assert mechanisms(rev) == mechanisms(full)[::-1]
    # Another seed changes the results.
    other = focal_mechanisms(
        dataset.catalog, dataset.inventory, dataset.model, n_trials=6, seed=4
    )
    assert mechanisms(other) != mechanisms(full)


def test_input_and_output_kinds(dataset):
    """
    ObsPy, pydantic and table inputs give the same mechanisms, as
    the input's kind.
    """
    args = (dataset.inventory, dataset.model)
    kw = dict(n_trials=4, seed=2)
    want = mechanisms(focal_mechanisms(dataset.catalog, *args, **kw))
    assert all(want)
    pyd = T.to_pydantic(dataset.catalog)
    out = focal_mechanisms(pyd, *args, **kw)
    assert isinstance(out, sc.Catalog) and out is not pyd
    assert mechanisms(out) == want
    assert all(not e.focal_mechanisms for e in pyd.events)
    for event in out.events:
        fm = event.focal_mechanisms[0]
        assert event.preferred_focal_mechanism_id == fm.resource_id
        assert fm.triggering_origin_id == event.preferred_origin_id
        assert fm.method_id.id == "smi:local/seis/method/hash"
    tables = to_tables(dataset.catalog)
    tab = focal_mechanisms(tables, *args, **kw)
    assert isinstance(tab, EventTables) and tab is not tables
    assert len(tables.focal_mechanisms) == 0
    assert mechanisms(tab) == want
    fm = tab.focal_mechanisms
    first = fm[fm.comments.map(lambda c: "solution 1 of" in c[0])]
    assert list(fm.preferred) == list(fm.resource_id.isin(first.resource_id))
    assert list(tab.events.preferred_focal_mechanism_id) == list(first.resource_id)


def test_repeated_events_get_the_same_result(dataset):
    """
    An event and its copy in one catalog (the same resource id) share their
    random stream and their S/P ratios, so they get the same mechanisms.
    """
    cat = dataset.catalog[:1] + to_catalog(dataset.catalog[:1])
    ratios = sp_ratios(dataset, double_couple_tensor(*MECHANISM, 1.0))
    ratios = ratios[ratios["event_id"] == str(cat[0].resource_id)]
    out = focal_mechanisms(
        cat, dataset.inventory, dataset.model, sp_ratios=ratios, n_trials=6
    )
    first, second = mechanisms(out)
    assert first == second and first
    assert "S/P ratios" in first[0][3]


def one_warning(record, category):
    found = [w for w in record if issubclass(w.category, category)]
    assert len(found) == 1, [str(w.message) for w in record]
    assert issubclass(category, SeisWarning)
    return str(found[0].message)


def test_warnings(dataset):
    cat = to_catalog(dataset.catalog)
    ids = [str(ev.resource_id) for ev in cat]
    # Too few polarities.
    cat[0].picks = cat[0].picks[:6]
    # Near the bottom of a 20000 m table with a large depth uncertainty: trial
    # depths below the table.
    cat[1].preferred_origin().depth = 19_000.0
    cat[1].preferred_origin().depth_errors.uncertainty = 5000.0
    # Too deep for the tables, and no longitude: skipped.
    cat[2].preferred_origin().depth = 25_000.0
    cat[3].preferred_origin().longitude = None
    extra = Event(origins=[Origin(latitude=1.0, longitude=2.0)])
    cat.append(extra)
    cat.append(Event())
    with pytest.warns(SeisWarning) as record:
        out = focal_mechanisms(
            cat,
            dataset.inventory,
            dataset.model,
            n_trials=10,
            settings={"dep2": 20000.0},
        )
    assert len(record) == 2
    skipped = one_warning(record, EventSkippedWarning)
    assert skipped.startswith("4 event(s) left out")
    assert f"{ids[2]} (below the takeoff tables)" in skipped
    assert f"{ids[3]} (origin without latitude, longitude or depth)" in skipped
    assert f"{cat[5].resource_id} (no origin)" in skipped
    [comment] = out[0].comments[len(cat[0].comments) :]
    begin = "HASH: no mechanism in this run "
    few = f"{begin}(F: {STATUS[1]}, 3 of min_picks 8 "
    assert comment.text == f"{few}within max_station_distance=120000 m)"
    assert len(out[1].comments) == len(cat[1].comments)
    assert [out[i].comments[-1].text for i in (2, 3, 4, 5)] == [
        f"{begin}(below the takeoff tables)",
        f"{begin}(origin without latitude, longitude or depth)",
        f"{begin}(origin without latitude, longitude or depth)",
        f"{begin}(no origin)",
    ]
    clamped = one_warning(record, AdjustedWarning)
    assert clamped.startswith(
        f"1 event(s) with depths moved to the end of the takeoff tables: {ids[1]} ("
    )
    assert clamped.endswith(" trials below)")
    # A source above the model.
    cat[0].preferred_origin().depth = -500.0
    with pytest.warns(AdjustedWarning, match=re.escape(f": {ids[0]} (above)")):
        focal_mechanisms(cat[:1], dataset.inventory, dataset.model, min_picks=1)
    assert not out[0].focal_mechanisms
    assert out[1].focal_mechanisms
    assert not out[2].focal_mechanisms and not out[3].focal_mechanisms
    # Gaps: E, with the measured gaps and their limits.
    with (
        engine_calls() as calls,
        pytest.warns(FitFailedWarning, match=r"\(E: azimuthal or takeoff") as w,
    ):
        focal_mechanisms(
            dataset.catalog[:1],
            dataset.inventory,
            dataset.model,
            max_azimuthal_gap=1.5,
            n_trials=1,
        )
    ((_, gaps),) = calls
    assert gaps["status"][0] == 2
    assert str(w[0].message).endswith(
        f"; azimuthal gap {gaps['azimuthal_gap'][0]:.4g} deg (max_azimuthal_gap 1.5), "
        f"takeoff gap {gaps['takeoff_gap'][0]:.4g} deg (max_takeoff_gap 60))"
    )


def test_routine_conditions_do_not_warn(dataset):
    """Trial depths above the surface are clamped to it silently."""
    cat = to_catalog(dataset.catalog)
    cat[1].preferred_origin().depth = 200.0
    cat[1].preferred_origin().depth_errors.uncertainty = 3000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = focal_mechanisms(cat, dataset.inventory, dataset.model, n_trials=10)
    assert all(ev.focal_mechanisms for ev in out)


def test_long_warning_lists_are_cut():
    cat = Catalog(events=[Event() for _ in range(25)])
    with pytest.warns(
        EventSkippedWarning, match=r"^25 event\(s\) left out.* and 5 more$"
    ):
        out = focal_mechanisms(cat)
    assert out is not cat
    assert all(not ev.focal_mechanisms for ev in out)


def test_invalid_arguments(dataset):
    """Before the catalog is read."""
    cat, models = Unreadable(), (dataset.inventory, dataset.model)
    ratios = sp_ratios(dataset, double_couple_tensor(*MECHANISM, 1.0))
    for args, kw, match in [
        ((None, dataset.model), {}, "^stations: needed with a velocity_model"),
        ((dataset.inventory,), {}, "^stations: has no effect without a velocity"),
        ((), dict(depth_uncertainty=5e3), "^depth_uncertainty: has no effect"),
        ((dataset.inventory, []), {}, "^velocity_model: give at least one"),
        (models, dict(bad_fraction=2.0), "bad_fraction"),
        (models, dict(n_trials=-1), "must not be negative"),
        (models, dict(seed=-1), "seed"),
        (models, dict(settings={"dang": 0.5}), "dang: must be a finite angle"),
        (models, dict(settings={"nmax0": 0}), "nmax0: must be at least 1"),
        (models, dict(settings={"cangle": -1.0}), "cangle"),
        (models, dict(settings={"prob_max": np.nan}), "prob_max"),
        (models, dict(settings={"dep2": -5000.0}), "depth"),
        (models, dict(settings={"nmc": 5}), "no 'nmc'; there are dang, nmax0"),
        (models, dict(settings={"sazi": 6.0}), "'sazi' has no effect with a vel"),
        (models, dict(settings={"sthe": 5.0}), "'sthe' has no effect with a vel"),
        ((), dict(settings={"dep2": 5e4}), "'dep2' has no effect with the rays"),
        (models, dict(settings={"qbadfac": 0.2}), "'qbadfac' .* polarities alone"),
        (
            models,
            dict(sp_ratios=ratios, settings={"qbadfac": -0.2}),
            "qbadfac",
        ),
        (
            models,
            dict(sp_ratios=ratios.assign(p=1.0)),
            "takes no column p, only event_id, ",
        ),
        (models, dict(depth_uncertainty=5e3, n_trials=1), "no effect with n_trials 1"),
        ((), dict(settings={"sazi": 6.0}, n_trials=1), "'sazi' .* n_trials 1"),
        ((), dict(settings={"sthe": 5.0}, n_trials=1), "'sthe' .* n_trials 1"),
        *(
            ((), {name: None}, f"^{name}: must be given, got None")
            for name in ("min_picks", "max_station_distance", "n_trials", "seed")
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            focal_mechanisms(cat, *args, **kw)


def test_input_catalog_is_unchanged(dataset):
    cat = dataset.catalog[:3] + Catalog([Event(resource_id="smi:local/no-origin")])
    with pytest.warns(EventSkippedWarning):
        out = focal_mechanisms(cat, dataset.inventory, dataset.model, n_trials=5)
    assert out is not cat and len(out) == len(cat)
    assert all(not e.focal_mechanisms for e in cat)
    assert all(e.preferred_focal_mechanism_id is None for e in cat)
    for old, new in zip(cat[:3], out[:3], strict=True):
        assert new.picks == old.picks and new.origins == old.origins
        assert new.preferred_focal_mechanism() is new.focal_mechanisms[0]
    assert not cat[3].comments and out[3].comments
    # Nothing to solve: a new catalog of the same events.
    with pytest.warns(EventSkippedWarning):
        empty = focal_mechanisms(cat[3:], dataset.inventory, dataset.model)
    assert empty[0].comments and not cat[3].comments


def test_input_equals_its_deep_copy(dataset):
    cat = to_catalog(dataset.catalog[:2])
    before = cat.copy()
    out = focal_mechanisms(cat, dataset.inventory, dataset.model, n_trials=5)
    assert cat == before
    assert all(e.preferred_focal_mechanism() is not None for e in out)
    tables = to_tables(cat)
    frames = copy.deepcopy(tables.as_dict())
    focal_mechanisms(tables, dataset.inventory, dataset.model, n_trials=5)
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])


def test_takeoff_table(dataset):
    table = takeoff_table(old_form(dataset.model), 100e3, 300e3)
    assert table.angles.shape == (151, 51)
    np.testing.assert_allclose(table.depths, np.arange(0.0, 101e3, 2e3))
    np.testing.assert_allclose(table.distances, np.arange(0.0, 301e3, 2e3))
    angle, kind = table.takeoff(np.array([0.0, 299e3, 2000e3]), np.array([10e3] * 3))
    # QuakeML angles: straight up from below the station is 180; far away
    # the first arrival is a refraction, which leaves downwards.
    assert angle[0] == pytest.approx(180.0, abs=1.0)
    assert 0.0 < angle[1] < 90.0
    assert np.isnan(angle[2])
    assert list(kind) == [2, 1, 0]
    # The same convention as seis.core.traveltime, which traces the same
    # rays independently.
    for dist, depth in [
        (5e3, 2e3),
        (30e3, 12e3),
        (60e3, 25e3),
        (80e3, 10e3),
        (100e3, 7e3),
    ]:
        (a,), _ = table.takeoff(np.array([dist]), np.array([depth]))
        _, b = first_arrival(dataset.model, depth, dist, "P")
        assert a == pytest.approx(b, abs=1.5), (dist, depth)
    # Nodes are returned unchanged by takeoff().
    a, _ = table.takeoff(table.distances[[5, 20]], table.depths[[3, 3]])
    np.testing.assert_allclose(a, table.angles[[5, 20], 3])
    # In whole steps from the top of the model, down to the depth asked for.
    high = takeoff_table(old_form(shifted(dataset.model, -300.0)), 100e3, 300e3)
    assert (high.depths[0], high.depths[-1]) == (-300.0, 101_700.0)


def legacy_gap_event():
    """One event of 15 downgoing rays with an azimuthal gap of 90.5 degrees."""
    az = np.append(np.arange(0.0, 261.0, 20.0), 269.5)
    n = len(az)
    pol = np.where(np.arange(n) % 2 == 0, 1, -1)
    return dict(
        azimuth=az,
        distance=np.full(n, 10e3),
        polarity=pol,
        impulsive=np.ones(n, bool),
        offsets=[0, n],
        takeoff=np.linspace(20.0, 80.0, n),
        azimuth_sigma=np.zeros(n),
        takeoff_sigma=np.zeros(n),
        max_takeoff_gap=90.0,
        n_trials=1,
        bad_fraction=0.5,
    )


def test_legacy_flag_truncates_gaps():
    fixed = engine(**legacy_gap_event())
    legacy = engine(**legacy_gap_event(), legacy_hash_v12=True)
    assert fixed["azimuthal_gap"][0] == pytest.approx(90.5)
    assert legacy["azimuthal_gap"][0] == 90.0
    assert fixed["status"][0] == 2
    assert fixed["quality"].dtype == np.dtype("U1")
    assert fixed["quality"][0] == "E"
    assert legacy["status"][0] == 0
    assert legacy["solution_quality"].dtype == np.dtype("U1")
    assert legacy["solution_quality"][0] in "ABCD"
    assert legacy["quality"][0] == legacy["solution_quality"][0]
    # Used takeoff angles are returned as given (QuakeML).
    np.testing.assert_allclose(legacy["used_takeoff"], legacy_gap_event()["takeoff"])


def test_arrival_details(with_arrivals):
    cat = to_catalog(with_arrivals.catalog)[:1]
    count = (
        focal_mechanisms(cat, n_trials=1)[0].focal_mechanisms[0].station_polarity_count
    )
    event = cat[0]
    origin = event.preferred_origin()
    p_picks = [p for p in event.picks if p.phase_hint == "P"]
    # No takeoff angle (and no other arrival at the station): unusable; no
    # polarity: skipped; an arrival's own takeoff angle uncertainty is used.
    origin.arrivals[0].takeoff_angle = None
    p_picks[2].polarity = "undecidable"
    origin.arrivals[1].takeoff_angle_errors.uncertainty = 1.0
    with pytest.warns(DataSkippedWarning) as record:
        out = focal_mechanisms(cat, n_trials=1)
    assert out[0].focal_mechanisms[0].station_polarity_count == count - 2
    pick = next(p for p in p_picks if p.resource_id == origin.arrivals[0].pick_id)
    wid = pick.waveform_id
    assert [str(w.message) for w in record] == [
        "1 observation(s) without an arrival ray at their station left out: "
        f"{event.resource_id} {wid.network_code}.{wid.station_code}" + MISSING_RAY_HINT
    ]


def test_sp_ratios_without_a_ray_or_an_event_warn(with_arrivals):
    """
    With given rays, S/P ratios at stations without an arrival ray are left
    out with one DataSkippedWarning, ratios of no event in the catalog with
    another. Ratios of an event the run skips are not reported
    again.
    """
    cat = to_catalog(with_arrivals.catalog)[:2]
    cat[1].origins = []  # skipped: no origin
    eid, skipped = str(cat[0].resource_id), str(cat[1].resource_id)
    ratios = pd.DataFrame(
        {
            "event_id": [eid, eid, "smi:local/elsewhere", "other", skipped],
            "network": ["XX", "XX", "XX", "XX", "XX"],
            "station": ["S000", "NOPE", "S000", "S001", "S000"],
            "sp_ratio": [2.0, 2.0, 2.0, 3.0, 2.0],
        }
    )
    with pytest.warns(SeisWarning) as record:
        out = focal_mechanisms(cat, sp_ratios=ratios, n_trials=2)
    assert sorted(w.category.__name__ for w in record) == [
        "DataSkippedWarning",
        "DataSkippedWarning",
        "EventSkippedWarning",
    ]
    assert {str(w.message) for w in record if w.category is DataSkippedWarning} == {
        "1 observation(s) without an arrival ray at their station left out: "
        f"{eid} XX.NOPE" + MISSING_RAY_HINT,
        "2 S/P ratio(s) of no event in the catalog left out: "
        "smi:local/elsewhere XX.S000, other XX.S001",
    }
    text = out[0].preferred_focal_mechanism().comments[0].text
    assert text.endswith("S/P ratios 1")


@pytest.mark.parametrize("wrap", [lambda m: m, lambda m: [m]])
def test_a_3d_velocity_model_is_refused(dataset, wrap):
    """HASH takes 1D models only and names the alternative."""
    grid = layered_to_grid(
        dataset.model,
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0, 1.0],
        "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0",
    )
    match = "HASH supports 1D velocity models only; .*seis.locate.nonlinloc.locate"
    with pytest.raises(ValueError, match=match):
        focal_mechanisms(dataset.catalog, dataset.inventory, wrap(grid))


def test_uncertainties_become_standard_deviations(with_arrivals):
    """
    A depth uncertainty at a confidence level becomes a standard deviation
    (HypoDD's 95%: divided by 1.959964; GrowClust's MAD at 50%: times
    1.4826); one without a level is used as it is. Takeoff angle
    uncertainties likewise.
    """
    cat = to_catalog(with_arrivals.catalog)[:3]
    for event, level in zip(cat, (95.0, 50.0, None), strict=True):
        origin = event.preferred_origin() or event.origins[-1]
        origin.depth_errors.uncertainty = 1959.964
        origin.depth_errors.confidence_level = level
        for arrival in origin.arrivals:
            arrival.takeoff_angle_errors.uncertainty = 19.59964
            arrival.takeoff_angle_errors.confidence_level = level
    tables = collect(cat, with_arrivals.inventory, True, sp_ratios=None)
    np.testing.assert_allclose(
        tables.events["depth_error"], [1000.0, 1959.964 * 1.482602, 1959.964], rtol=1e-6
    )
    given = collect(cat, None, False, sp_ratios=None)
    sigma = given.observations.groupby(np.repeat(np.arange(3), np.diff(given.offsets)))
    np.testing.assert_allclose(
        sigma["takeoff_sigma"].first(), [10.0, 19.59964 * 1.482602, 19.59964], rtol=1e-6
    )


def test_uncertainty_at_an_edge_level(with_arrivals):
    """A depth uncertainty at a level just below 100 % is converted."""
    cat = to_catalog(with_arrivals.catalog)[:1]
    errors = cat[0].preferred_origin().depth_errors
    errors.uncertainty = 1959.964
    errors.confidence_level = float(np.nextafter(100.0, 0.0))
    inputs = collect(cat, with_arrivals.inventory, True, sp_ratios=None)
    np.testing.assert_allclose(
        inputs.events["depth_error"], [1959.964 / 8.262956071936543]
    )


def test_ray_azimuth_is_preferred(with_arrivals):
    """An arrival's ray azimuth (``takeoff_azimuth``, NonLinLoc's) is used
    in place of the station azimuth (which is used without one)."""
    t = T.to_tables(to_catalog(with_arrivals.catalog)[:1])
    station = t.arrivals["azimuth"].to_numpy()
    before = collect(t, None, False, sp_ratios=None)
    assert np.isin(before.observations["azimuth"], station).all()
    ray = (station + 40.0) % 360.0
    t = t.replace(arrivals=t.arrivals.assign(takeoff_azimuth=ray))
    after = collect(t, None, False, sp_ratios=None)
    used = after.observations["azimuth"].to_numpy()
    assert len(used) == len(before.observations) > 0
    assert np.isin(used, ray).all() and not np.isin(used, station).any()


def test_fixed_depths_are_in_the_comment(with_arrivals):
    """A depth of the type "operator assigned" was not found, whatever error
    its origin states (catalogs give some 2 km)."""
    ds = with_arrivals
    tables = to_tables(ds.catalog)
    o = tables.origins
    kinds = np.where(np.arange(len(o)) == 1, "operator assigned", "from location")
    assigned = tables.replace(
        origins=o.assign(depth_type=kinds, depth_uncertainty=1900.0)
    )
    args = (ds.inventory, ds.model)

    def fixed(cat, *args, **kw):
        found = mechanisms(focal_mechanisms(cat, *args, **kw))
        return ["the depth was fixed" in event[0][-1] for event in found]

    alone = [False, True, False, False]
    assert fixed(assigned, *args, n_trials=4) == alone
    # The rays of its arrivals were traced from that depth too.
    assert fixed(assigned, n_trials=4) == alone
    # Only marked depths are named, not equal ones.
    assert not any(
        fixed(tables.replace(origins=o.assign(depth=10_000.0)), *args, n_trials=4)
    )


def test_narrow_rings_are_in_the_comment():
    """The angles are from the vertical, up or down: 40 and 140 degrees are one
    cone of the focal sphere."""
    out = {
        "status": np.zeros(4),
        "used_event": np.array([0, 0, 0, 1, 1, 1, 3, 3]),
        "used_takeoff": np.array([27.0, 35.0, 30.0, 20.0, 90.0, 140.0, 40.0, 140.0]),
    }
    first, second, third, last = _ring_notes(out)
    assert "a ring from 27 to 35 deg from the vertical" in first
    assert second == third == "" and "from 40 to 40 deg" in last


KINDS = {"obspy": to_catalog, "pydantic": T.to_pydantic, "tables": to_tables}
RAY = ["azimuth", "takeoff_angle"]


@pytest.mark.parametrize("kind", KINDS)
def test_arrivals_without_a_ray_get_that_of_hash(dataset, with_arrivals, kind):
    """
    The arrivals lose some or all of their known rays: HASH's own, traced from
    its table of takeoff angles, take the place of what is missing (within 1.5
    degrees, as in `test_takeoff_table()`), and nothing else changes.
    """
    known = to_tables(with_arrivals.catalog)
    arrivals, picks = known.arrivals, known.picks
    arrivals[RAY] = np.nan
    # Rays of the catalog, whole or half, which HASH traces otherwise.
    arrivals.loc[0, RAY] = [1.0, 2.0]
    arrivals.loc[1, "azimuth"] = 3.0
    arrivals.loc[2, "takeoff_angle"] = 4.0
    # Arrivals that HASH does not use: without a polarity, of another origin.
    picks.loc[picks["resource_id"] == arrivals.loc[5, "pick_id"], "polarity"] = ""
    other = known.origins.iloc[:1].assign(
        resource_id="smi:local/other", preferred=False
    )
    theirs = arrivals.iloc[[7]].assign(
        origin_id="smi:local/other", resource_id="smi:local/arrival"
    )
    # A second arrival of the pick of the first one, whose ray HASH traces too.
    twin = arrivals.iloc[[0]].assign(
        azimuth=np.nan, takeoff_angle=np.nan, resource_id="smi:local/twin"
    )
    given = known.replace(
        picks=picks,
        origins=pd.concat([other, known.origins], ignore_index=True),
        arrivals=pd.concat([twin, arrivals, theirs], ignore_index=True),
    )
    source = KINDS[kind](given)
    before = to_tables(source)
    args = (dataset.inventory, dataset.model)
    out = focal_mechanisms(source, *args, n_trials=5)
    assert type(out) is type(source)
    for name, table in to_tables(source).as_dict().items():
        pd.testing.assert_frame_equal(table, before.as_dict()[name])

    old, new = before.arrivals, to_tables(out).arrivals
    pd.testing.assert_frame_equal(new.drop(columns=RAY), old.drop(columns=RAY))
    key = ["event_id", "origin_id", "resource_id"]
    rays = known.arrivals[[*key, *RAY]]
    rays = pd.concat([rays, rays.iloc[:1].assign(resource_id="smi:local/twin")])
    truth = old[key].merge(rays, how="left", on=key)[RAY]
    index = old.reset_index().set_index("resource_id")["index"]
    row = [index[rid] for rid in arrivals["resource_id"]]
    unused = [row[5], index["smi:local/arrival"]]
    assert new.loc[unused, RAY].isna().all(axis=None)
    assert new.loc[row[0], RAY].tolist() == [1.0, 2.0]
    assert new.loc[row[1], "azimuth"] == 3.0
    assert new.loc[row[2], "takeoff_angle"] == 4.0
    filled = old[RAY].isna()
    filled.loc[unused] = False
    assert filled.sum().tolist() == [len(arrivals) - 2, len(arrivals) - 2]
    assert not (filled & new[RAY].isna()).any(axis=None)
    off = (new[RAY] - truth).abs().where(filled)
    assert off["azimuth"].max() < 1e-6 and off["takeoff_angle"].max() < 1.5
    # The mechanisms are those of the catalog without arrivals.
    bare = given.replace(arrivals=arrivals.iloc[:0])
    assert mechanisms(out) == mechanisms(focal_mechanisms(bare, *args, n_trials=5))


def test_the_rays_are_those_of_the_first_trial(with_arrivals):
    """
    The first model and the origin's depth, whatever the other trials take,
    for the events without a mechanism too.
    """
    data = with_arrivals
    known = to_tables(data.catalog)
    bare = known.replace(arrivals=known.arrivals.drop(columns=RAY))
    slow = data.model.replace(vp=[4800.0, 6000.0, 6800.0, 8000.0])

    def rays(model, **kw):
        out = focal_mechanisms(bare, data.inventory, model, **kw)
        return out.arrivals[RAY]

    one = rays(data.model, n_trials=1)
    assert one.notna().all(axis=None)
    many = rays([data.model, slow], n_trials=7, depth_uncertainty=3000.0)
    pd.testing.assert_frame_equal(many, one)
    assert (rays(slow, n_trials=1)["takeoff_angle"] != one["takeoff_angle"]).any()
    with pytest.warns(FitFailedWarning, match="gap too large"):
        failed = rays(data.model, n_trials=1, max_azimuthal_gap=1.0)
    pd.testing.assert_frame_equal(failed, one)


def test_no_ray_is_added_without_an_arrival_or_a_model(dataset, with_arrivals):
    """An origin without arrivals gets none, and the rays of the catalog,
    the only ones without a model, stay as they are."""
    tables = to_tables(dataset.catalog)
    assert tables.arrivals.empty
    out = focal_mechanisms(tables, dataset.inventory, dataset.model, n_trials=2)
    assert out.arrivals.empty
    # (HASH takes the ray of another P pick of the station for that arrival)
    known = to_tables(with_arrivals.catalog)
    first = known.picks[known.picks["resource_id"] == known.arrivals["pick_id"][0]]
    twin = first.assign(resource_id="smi:local/twin", polarity="")
    arrivals = known.arrivals
    link = arrivals.iloc[[0]].assign(
        pick_id="smi:local/twin", resource_id="smi:local/a"
    )
    arrivals.loc[0, RAY] = np.nan
    known = known.replace(
        picks=pd.concat([known.picks, twin], ignore_index=True),
        arrivals=pd.concat([arrivals, link], ignore_index=True),
    )
    out = focal_mechanisms(known, n_trials=2)
    pd.testing.assert_frame_equal(out.arrivals, known.arrivals)
