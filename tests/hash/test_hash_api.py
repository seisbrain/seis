"""The ObsPy-level HASH API against synthetic truth."""

from __future__ import annotations

import copy
import inspect
import re
import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from hash_helpers import (
    add_arrivals,
    preferred,
    shifted,
    sp_ratios,
    true_origins,
)
from obspy import Catalog
from obspy.core.event import Event, Origin, OriginUncertainty, ResourceIdentifier
from obspy.geodetics import gps2dist_azimuth
from shared import Unreadable, make_synthetic, rotation

from seis.core import _pydantic as sc
from seis.core import tables as T
from seis.core import to_obspy
from seis.core.stations import channel_table
from seis.core.tables import EventTables, stream_ids, to_tables
from seis.core.traveltime import first_arrival
from seis.core.velocity import layered_model, layered_to_grid
from seis.examples import radiation
from seis.source import double_couple_tensor
from seis.source.hash import (
    DEFAULTS,
    STATUS,
    focal_mechanism_inputs,
    focal_mechanisms,
    focal_mechanisms_arrays,
    takeoff_table,
)
from seis.source.hash._catalog import MISSING_RAY_HINT, collect
from seis.warnings import (
    DepthClampedWarning,
    DuplicateWarning,
    EventSkippedWarning,
    MechanismFailedWarning,
    MissingRayWarning,
    MissingStationWarning,
    PoorFitWarning,
    RatioSkippedWarning,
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
    moment tensor (largest T, smallest P), and the grade, probability and
    acceptable count of focal_mechanisms_arrays are columns."""
    tables = focal_mechanisms(
        to_tables(dataset.catalog), dataset.inventory, dataset.model
    )
    fms = tables.focal_mechanisms
    assert len(fms) and fms[["t_azimuth", "p_plunge", "n_azimuth"]].notna().all().all()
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
    inputs = focal_mechanism_inputs(dataset.catalog, dataset.inventory, dataset.model)
    out = focal_mechanisms_arrays(**inputs)
    assert fms["quality"].tolist() == [str(q) for q in out["solution_quality"]]
    np.testing.assert_array_equal(fms["probability"], out["probability"])
    np.testing.assert_array_equal(
        fms["n_acceptable"], out["n_acceptable"][out["solution_event"]]
    )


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
    path = tmp_path / "hash.xml"
    cat.write(str(path), format="QUAKEML", validate=True)
    names = ["t_azimuth", "t_plunge", "p_azimuth", "p_plunge", "n_azimuth"]
    names += ["n_plunge", "quality", "probability", "n_acceptable"]
    for kind in (cat, obspy.read_events(str(path))):
        got = to_tables(kind).focal_mechanisms
        pd.testing.assert_frame_equal(got[names], want[names])


def test_given_rays_recover_the_true_mechanism(with_arrivals):
    # The arrival angles are exact: small uncertainties.
    cat = focal_mechanisms(
        with_arrivals.catalog, azimuth_uncertainty=2.0, takeoff_uncertainty=3.0
    )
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
    model whose surface is 2000 m above sea level with every source 2000 m
    shallower is the same problem, and gives the same mechanisms.
    """
    high = shifted(dataset.model, -2000.0)
    raised = to_obspy(dataset.catalog)
    for event in raised:
        event.preferred_origin().depth -= 2000.0
    kw = dict(n_trials=4, seed=2)
    a = focal_mechanisms(dataset.catalog, dataset.inventory, dataset.model, **kw)
    b = focal_mechanisms(raised, dataset.inventory, high, **kw)
    assert [m[0][0] for m in mechanisms(a)] == [m[0][0] for m in mechanisms(b)]
    # The tables follow the model: they start at its surface.
    table = takeoff_table(high, max_depth=98000.0)
    assert table.depths[0] == -2000.0
    np.testing.assert_array_equal(table.angles, takeoff_table(dataset.model).angles)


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
    ds.catalog = to_obspy(ds.catalog)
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
        warnings.simplefilter("ignore", MechanismFailedWarning)
        moved = focal_mechanisms(dataset.catalog, decoy, dataset.model, **kw)
    assert mechanisms(moved) != want


def test_sp_ratios(dataset):
    ratios = sp_ratios(dataset, double_couple_tensor(*MECHANISM, 1.0))
    cat = focal_mechanisms(
        dataset.catalog, dataset.inventory, dataset.model, sp_ratios=ratios
    )
    # Off by up to 18 degrees over several seeds (the original: 13).
    check_catalog(cat, dataset.catalog, 20.0)
    assert "S/P ratios" in cat[0].preferred_focal_mechanism().comments[0].text
    # Ratios that are not positive numbers, or of unknown stations, are
    # left out, each kind with one warning.
    eid = str(dataset.catalog[0].resource_id)
    junk = pd.DataFrame(
        {
            "event_id": [eid] * 5,
            "network": ["XX"] * 5,
            "station": ["S000", "S001", "S002", "NOPE", "GONE"],
            "sp_ratio": [-1.0, 0.0, np.nan, 2.0, 3.0],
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
    assert one_warning(record, RatioSkippedWarning) == (
        f"3 S/P ratio(s) not positive numbers left out: {eid} XX.S000 (-1.0), "
        f"{eid} XX.S001 (0.0), {eid} XX.S002 (nan)"
    )
    assert one_warning(record, MissingStationWarning) == (
        "2 observation(s) at stations without coordinates left out: XX.NOPE, XX.GONE"
    )
    assert "S/P" not in cat[0].preferred_focal_mechanism().comments[0].text
    with pytest.raises(ValueError, match="missing columns"):
        focal_mechanisms(dataset.catalog, sp_ratios=junk.drop(columns="sp_ratio"))


def test_wrong_sp_ratios_warn():
    """P/S for S/P, or the logarithm, can give grade A to wrong mechanisms;
    right ratios with the scatter that ``sp_noise`` assumes do not warn."""
    ds = true_origins(make_synthetic(n_events=8, n_stations=30, seed=3))
    ratios = sp_ratios(ds, double_couple_tensor(*MECHANISM, 1.0))
    ratios["sp_ratio"] *= 4.9  # HASH's $(v_P / v_S)^3$
    args = (ds.catalog, ds.inventory, ds.model)
    for noise in (0.15, 0.3, 0.5):
        scatter = np.random.default_rng(1).normal(0.0, noise, len(ratios))
        right = ratios.assign(sp_ratio=ratios.sp_ratio * 10**scatter)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            focal_mechanisms(*args, sp_ratios=right, sp_noise=noise)
    for wrong in (1 / ratios.sp_ratio, np.log10(ratios.sp_ratio).clip(lower=1e-3)):
        with pytest.warns(PoorFitWarning, match="misfit their mechanism") as got:
            focal_mechanisms(*args, sp_ratios=ratios.assign(sp_ratio=wrong))
        assert len(got) == 1
        assert int(str(got[0].message).split()[0]) >= 6


def test_the_misfit_of_ratios_with_the_legacy_switch_says_nothing_of_them():
    """HASH v1.2's is that of another mechanism: right ratios do not warn."""
    ds = true_origins(make_synthetic(n_events=1, n_stations=30, seed=3))
    ratios = sp_ratios(ds, double_couple_tensor(*MECHANISM, 1.0))
    ratios["sp_ratio"] *= 4.9
    kw = dict(sp_ratios=ratios, sp_noise=0.15, n_trials=2, legacy_hash_v12=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat = focal_mechanisms(ds.catalog, ds.inventory, ds.model, **kw)
    assert "S/P ratios 26, misfit 0.50" in mechanisms(cat)[0][0][-1]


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
        with pytest.warns(RatioSkippedWarning, match=r"^1 S/P ratio.*XX\.S005"):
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
        azimuth_uncertainty=2.0,
        takeoff_uncertainty=3.0,
    )
    check_catalog(cat, with_arrivals.catalog, MAX_ROTATION)


def test_sp_ratios_keep_the_rays_of_undecidable_picks(with_arrivals):
    """
    An S/P ratio takes the ray of its station's P arrival whatever that
    pick's polarity, and emergent polarities are not used with ratios.
    """
    cat = to_obspy(with_arrivals.catalog)[:1]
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
    a = focal_mechanisms_arrays(impulsive=impulsive, **kw)
    b = focal_mechanisms_arrays(impulsive=emergent, **kw)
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
    A P pick without an onset counts as emergent, with S/P ratios as
    impulsive (emergent ones are left out then); an arrival without a
    distance counts as 0 m, so max_station_distance never leaves it out.
    """
    base = to_obspy(with_arrivals.catalog)[:2]
    kw = dict(n_trials=4, seed=1)
    ratios = sp_ratios(with_arrivals, double_couple_tensor(*MECHANISM, 1.0))
    ratios = ratios[ratios["event_id"].isin([str(e.resource_id) for e in base])]
    out, both = {}, {}
    for onset in (None, "emergent", "questionable", "impulsive"):
        cat = base.copy()
        for event in cat:
            for pick in event.picks:
                pick.onset = onset
        out[onset] = mechanisms(focal_mechanisms(cat, **kw))
        # With S/P ratios emergent polarities are not used.
        with_sp = focal_mechanisms(cat, sp_ratios=ratios, **kw)
        counts = [e.preferred_focal_mechanism().station_polarity_count for e in with_sp]
        both[onset] = mechanisms(with_sp)
        if onset in (None, "impulsive"):
            assert all(counts), counts
        else:
            assert not any(counts), (onset, counts)
    assert out[None] == out["emergent"]
    assert both[None] == both["impulsive"] != both["emergent"]
    # Distances: none within 1000 m, unless missing.
    with pytest.warns(MechanismFailedWarning):
        far = focal_mechanisms(base, max_station_distance=1000.0, **kw)
    assert not any(ev.focal_mechanisms for ev in far)
    cat = base.copy()
    for event in cat:
        for arrival in event.preferred_origin().arrivals:
            arrival.distance = None
    near = focal_mechanisms(cat, max_station_distance=1000.0, **kw)
    assert mechanisms(near) == mechanisms(focal_mechanisms(base, **kw))


def test_depth_uncertainty_defaults_to_1000_m(dataset):
    """``None``, 1000 m and 0 (HASH's 1 km) perturb depths alike."""
    cat = to_obspy(dataset.catalog)[:2]
    for event in cat:
        event.preferred_origin().depth_errors.uncertainty = None
    args = (cat, dataset.inventory, dataset.model)
    kw = dict(n_trials=8, seed=2)
    want = mechanisms(focal_mechanisms(*args, **kw))
    assert mechanisms(focal_mechanisms(*args, depth_uncertainty=1000.0, **kw)) == want
    assert mechanisms(focal_mechanisms(*args, depth_uncertainty=0.0, **kw)) == want
    assert mechanisms(focal_mechanisms(*args, depth_uncertainty=3000.0, **kw)) != want


def test_a_given_uncertainty_counts_for_all(dataset, with_arrivals):
    """Also where the arrivals and origins have their own, which count
    without it."""
    cat = to_obspy(with_arrivals.catalog)[:2]
    for event in cat:
        for arrival in event.preferred_origin().arrivals:
            arrival.takeoff_angle_errors.uncertainty = 1.0
    own = focal_mechanisms(cat, n_trials=8)
    given = focal_mechanisms(cat, takeoff_uncertainty=40.0, n_trials=8)
    plain = to_obspy(with_arrivals.catalog)[:2]
    for event in plain:
        for arrival in event.preferred_origin().arrivals:
            arrival.takeoff_angle_errors.uncertainty = None
    one = focal_mechanisms(plain, takeoff_uncertainty=1.0, n_trials=8)
    forty = focal_mechanisms(plain, takeoff_uncertainty=40.0, n_trials=8)
    assert mechanisms(own) == mechanisms(one)
    assert mechanisms(given) == mechanisms(forty) != mechanisms(own)
    cat = to_obspy(dataset.catalog)[:2]
    for event, error in zip(cat, (300.0, None), strict=True):
        event.preferred_origin().depth_errors.uncertainty = error
    args = (cat, dataset.inventory, dataset.model)
    for error, sigma in ((None, [300.0, 1000.0]), (5000.0, [5000.0] * 2)):
        inputs = focal_mechanism_inputs(*args, depth_uncertainty=error)
        assert inputs["depth_sigma"].tolist() == sigma


def test_nan_uncertainties_are_missing(dataset, with_arrivals):
    """A NaN uncertainty means missing: the default replaces it, as None."""
    nan, unset = (
        to_obspy(with_arrivals.catalog)[:2],
        to_obspy(with_arrivals.catalog)[:2],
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
    nan, unset = to_obspy(dataset.catalog)[:2], to_obspy(dataset.catalog)[:2]
    for cat, value in [(nan, float("nan")), (unset, None)]:
        for event in cat:
            event.preferred_origin().depth_errors.uncertainty = value
    args = (dataset.inventory, dataset.model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        want = mechanisms(focal_mechanisms(unset, *args, **kw))
        assert all(want) and mechanisms(focal_mechanisms(nan, *args, **kw)) == want


@pytest.mark.parametrize("value", [float("inf"), -float("inf")])
def test_infinite_uncertainties_fail_the_event(dataset, with_arrivals, value):
    """An infinite uncertainty is invalid: quality F and a warning."""
    cat = to_obspy(with_arrivals.catalog)[:2]
    cat[0].preferred_origin().arrivals[0].takeoff_angle_errors.uncertainty = value
    invalid = rf"{cat[0].resource_id} \(F: {STATUS[4]}\)"
    with pytest.warns(MechanismFailedWarning, match=invalid):
        out = focal_mechanisms(cat, n_trials=8)
    assert not out[0].focal_mechanisms and out[1].focal_mechanisms
    cat = to_obspy(dataset.catalog)[:2]
    cat[0].preferred_origin().depth_errors.uncertainty = value
    invalid = rf"{cat[0].resource_id} \(F: {STATUS[4]}\)"
    with pytest.warns(MechanismFailedWarning, match=invalid):
        out = focal_mechanisms(cat, dataset.inventory, dataset.model, n_trials=8)
    assert not out[0].focal_mechanisms and out[1].focal_mechanisms


def test_events_without_a_resource_id_get_their_own_streams(dataset):
    """
    Events read without a resource id get content ids, so each has its own
    random stream, which does not depend on the other events.
    """
    cat = to_obspy(dataset.catalog)[:3]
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
    cat = to_obspy(dataset.catalog)[:3]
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
    cat = to_obspy(dataset.catalog)[:2]
    cat[0].picks.append(cat[0].picks[0].copy())
    with pytest.warns(DuplicateWarning, match="repeat a resource id") as rec:
        out = focal_mechanisms(cat, *args, n_trials=6)
    assert {w.category for w in rec} == {DuplicateWarning}  # nothing else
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


def test_inplace_is_gone(dataset):
    with pytest.raises(TypeError, match="inplace"):
        focal_mechanisms({}, inplace=True)


def test_repeated_events_get_the_same_result(dataset):
    """
    An event and its copy in one catalog (the same resource id) share their
    random stream and their S/P ratios, so they get the same mechanisms.
    """
    cat = dataset.catalog[:1] + to_obspy(dataset.catalog[:1])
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
    cat = to_obspy(dataset.catalog)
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
            cat, dataset.inventory, dataset.model, n_trials=10, max_depth=20000.0
        )
    assert len(record) == 3
    skipped = one_warning(record, EventSkippedWarning)
    assert skipped.startswith("4 event(s) left out")
    assert f"{ids[2]} (below the takeoff tables)" in skipped
    assert f"{ids[3]} (origin without latitude, longitude or depth)" in skipped
    assert f"{cat[5].resource_id} (no origin)" in skipped
    failed = one_warning(record, MechanismFailedWarning)
    assert failed == f"1 event(s) without a mechanism: {ids[0]} (F: {STATUS[1]})"
    clamped = one_warning(record, DepthClampedWarning)
    assert clamped.startswith(
        f"1 event(s) with trial depths below the takeoff tables: {ids[1]} ("
    )
    assert not out[0].focal_mechanisms
    assert out[1].focal_mechanisms
    assert not out[2].focal_mechanisms and not out[3].focal_mechanisms
    # Gaps: E, with the measured gaps and their limits.
    with pytest.warns(MechanismFailedWarning, match=r"\(E: azimuthal or takeoff") as w:
        focal_mechanisms(
            dataset.catalog[:1],
            dataset.inventory,
            dataset.model,
            max_azimuthal_gap=1.5,
            n_trials=1,
        )
    inputs = focal_mechanism_inputs(
        dataset.catalog[:1], dataset.inventory, dataset.model
    )
    gaps = focal_mechanisms_arrays(**inputs, max_azimuthal_gap=1.5, n_trials=1)
    assert gaps["status"][0] == 2
    assert str(w[0].message).endswith(
        f"; azimuthal gap {gaps['azimuthal_gap'][0]:.1f} deg (max 1.5), "
        f"takeoff gap {gaps['takeoff_gap'][0]:.1f} deg (max 60))"
    )


def test_routine_conditions_do_not_warn(dataset):
    """Trial depths above the surface are clamped to it silently."""
    cat = to_obspy(dataset.catalog)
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


def test_defaults_come_from_rust():
    for func in (focal_mechanisms, focal_mechanisms_arrays):
        sig = inspect.signature(func)
        for name in DEFAULTS:
            if name in sig.parameters:
                assert sig.parameters[name].default is None, name
    assert DEFAULTS["min_observations"] == 8
    assert DEFAULTS["n_trials"] == 30
    assert DEFAULTS["table_max_depth"] == 100000.0
    # Same names in both layers (the catalog has no max_output: it keeps
    # only the solutions).
    catalog_names = set(inspect.signature(focal_mechanisms).parameters)
    array_names = set(inspect.signature(focal_mechanisms_arrays).parameters)
    hash_names = {k for k in DEFAULTS if not k.startswith(("table_", "max_"))}
    # The catalog's ray uncertainties fill the arrays' per-observation ones.
    catalog_only = {"azimuth_uncertainty", "takeoff_uncertainty", "depth_uncertainty"}
    assert DEFAULTS["depth_uncertainty"] == 1000.0
    assert catalog_only <= catalog_names - array_names
    assert hash_names - {"use_sp_ratios"} - catalog_only <= catalog_names & array_names
    assert {"max_mechanisms", "max_station_distance"} <= catalog_names & array_names


@pytest.mark.parametrize(
    ("func", "prefix"),
    [
        (focal_mechanisms, ""),
        (focal_mechanism_inputs, ""),
        (focal_mechanisms_arrays, ""),
        (takeoff_table, "table_"),
    ],
)
def test_docstring_parameters_match_signature(func, prefix):
    """Each parameter has one numpydoc entry, whose default is DEFAULTS'."""
    section = inspect.getdoc(func).split("Parameters\n----------\n")[1]
    section = section.split("\n\n")[0]
    entries = re.findall(r"^(\w+) : .*?(?:, default (\S+))?$", section, re.M)
    public = [n for n in inspect.signature(func).parameters if not n.startswith("_")]
    assert [name for name, _ in entries] == public
    for name, default in entries:
        if prefix + name in DEFAULTS:
            assert default == str(DEFAULTS[prefix + name]).removesuffix(".0"), name


def test_invalid_arguments(dataset):
    with pytest.raises(ValueError, match="stations are needed"):
        focal_mechanisms(dataset.catalog, velocity_models=dataset.model)
    with pytest.raises(ValueError, match="at least one velocity model"):
        focal_mechanisms(dataset.catalog, dataset.inventory, [])
    model = (dataset.catalog, dataset.inventory, dataset.model)
    for kw, match in [
        (dict(grid_spacing=0.5), "grid_spacing"),
        (dict(bad_fraction=2.0), "bad_fraction"),
        (dict(n_trials=-1), "must not be negative"),
        (dict(max_mechanisms=0), "max_mechanisms"),
        (dict(seed=-1), "seed"),
    ]:
        with pytest.raises(ValueError, match=match):
            focal_mechanisms(*model, **kw)


def test_parameters_are_checked_before_the_catalog_is_read(dataset):
    for kw, match in [
        (dict(grid_spacing=0.5), "grid_spacing"),
        (dict(seed=-1), "seed"),
        (dict(max_depth=-5000.0), "depth"),
    ]:
        with pytest.raises(ValueError, match=match):
            focal_mechanisms(Unreadable(), dataset.inventory, dataset.model, **kw)


def test_input_catalog_is_unchanged_and_shared(dataset):
    cat = dataset.catalog[:3] + Catalog([Event(resource_id="smi:local/no-origin")])
    with pytest.warns(EventSkippedWarning):
        out = focal_mechanisms(cat, dataset.inventory, dataset.model, n_trials=5)
    assert out is not cat and len(out) == len(cat)
    assert all(not e.focal_mechanisms for e in cat)
    assert all(e.preferred_focal_mechanism_id is None for e in cat)
    # Each changed event is new and shares the unchanged objects (picks,
    # origins) with the input, which is immutable; an unchanged event is
    # the input's.
    for old, new in zip(cat[:3], out[:3], strict=True):
        assert new is not old
        assert all(a is b for a, b in zip(new.picks, old.picks, strict=True))
        assert all(a is b for a, b in zip(new.origins, old.origins, strict=True))
        assert new.preferred_focal_mechanism() is new.focal_mechanisms[0]
    assert out[3] is cat[3] and not out[3].focal_mechanisms
    # Nothing to solve: a new catalog of the same events.
    with pytest.warns(EventSkippedWarning):
        empty = focal_mechanisms(cat[3:], dataset.inventory, dataset.model)
    assert empty is not cat and empty[0] is cat[3]


def test_input_equals_its_deep_copy(dataset):
    cat = to_obspy(dataset.catalog[:2])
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
    table = takeoff_table(dataset.model)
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
    small = takeoff_table(
        dataset.model,
        max_depth=20e3,
        max_distance=40e3,
        depth_spacing=4e3,
        distance_spacing=5e3,
    )
    assert small.angles.shape == (9, 6)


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
    fixed = focal_mechanisms_arrays(**legacy_gap_event())
    legacy = focal_mechanisms_arrays(**legacy_gap_event(), legacy_hash_v12=True)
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
    cat = to_obspy(with_arrivals.catalog)[:1]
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
    with pytest.warns(MissingRayWarning) as record:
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
    out with a MissingRayWarning; ratios of no event in the catalog with a
    RatioSkippedWarning. Ratios of an event the run skips are not reported
    again.
    """
    cat = to_obspy(with_arrivals.catalog)[:2]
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
    assert {w.category for w in record} == {
        EventSkippedWarning,
        MissingRayWarning,
        RatioSkippedWarning,
    }
    assert len(record) == 3
    assert one_warning(record, MissingRayWarning) == (
        "1 observation(s) without an arrival ray at their station left out: "
        f"{eid} XX.NOPE" + MISSING_RAY_HINT
    )
    assert one_warning(record, RatioSkippedWarning) == (
        "2 S/P ratio(s) of no event in the catalog left out: "
        "smi:local/elsewhere XX.S000, other XX.S001"
    )
    assert "S/P ratios 1," in out[0].preferred_focal_mechanism().comments[0].text


def test_catalog_api_asks_for_no_acceptable_mechanisms(dataset, monkeypatch):
    """The catalog keeps only the solutions, so it requests no rows of
    acceptable mechanisms."""
    import seis.source.hash.core as core

    seen = []

    def spy(*args, **kw):
        out = real(*args, **kw)
        seen.append((len(args[4]) - 1, kw["max_output"], len(out["acceptable_event"])))
        return out

    real = core._hash.focal_mechanisms
    binding = {"focal_mechanisms": spy, "check_params": core._hash.check_params}
    monkeypatch.setattr(core, "_hash", type("H", (), binding))
    focal_mechanisms(dataset.catalog[:1], dataset.inventory, dataset.model, n_trials=2)
    # One call, of the event (parameters are checked by check_params).
    assert seen == [(1, 0, 0)]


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
    uncertainties likewise, and the horizontal one as a level of two
    dimensions (95%: divided by 2.447747).
    """
    cat = to_obspy(with_arrivals.catalog)[:3]
    for event, level in zip(cat, (95.0, 50.0, None), strict=True):
        origin = event.preferred_origin() or event.origins[-1]
        origin.depth_errors.uncertainty = 1959.964
        origin.depth_errors.confidence_level = level
        origin.origin_uncertainty = OriginUncertainty(
            horizontal_uncertainty=2447.747, confidence_level=level
        )
        for arrival in origin.arrivals:
            arrival.takeoff_angle_errors.uncertainty = 19.59964
            arrival.takeoff_angle_errors.confidence_level = level
    tables = collect(cat, with_arrivals.inventory, True, sp_ratios=None)
    np.testing.assert_allclose(
        tables.events["depth_error"], [1000.0, 1959.964 * 1.482602, 1959.964], rtol=1e-6
    )
    np.testing.assert_allclose(
        tables.events["horizontal_error"],
        [1000.0, 2447.747 / np.sqrt(2.0 * np.log(2.0)), 2447.747],
        rtol=1e-6,
    )
    given = collect(cat, None, False, sp_ratios=None)
    sigma = given.observations.groupby(np.repeat(np.arange(3), np.diff(given.offsets)))
    np.testing.assert_allclose(
        sigma["takeoff_sigma"].first(), [10.0, 19.59964 * 1.482602, 19.59964], rtol=1e-6
    )


def test_uncertainties_at_the_edge_levels(with_arrivals):
    """
    A depth uncertainty of 0 is not given at any level, the edge levels
    included (the engine's default), and one at a level just below 100 % is
    converted. After #60's first version, both were infinite, which failed
    the event.
    """
    cat = to_obspy(with_arrivals.catalog)[:3]
    top = float(np.nextafter(100.0, 0.0))
    for event, (value, level) in zip(
        cat, [(0.0, top), (0.0, 1e-15), (1959.964, top)], strict=True
    ):
        origin = event.preferred_origin() or event.origins[-1]
        origin.depth_errors.uncertainty = value
        origin.depth_errors.confidence_level = level
    tables = collect(cat, with_arrivals.inventory, True, sp_ratios=None)
    np.testing.assert_allclose(
        tables.events["depth_error"], [1000.0, 1000.0, 1959.964 / 8.262956071936543]
    )


def test_ray_azimuth_is_preferred(with_arrivals):
    """An arrival's ray azimuth (``takeoff_azimuth``, NonLinLoc's) is used
    in place of the station azimuth (which is used without one)."""
    t = T.to_tables(to_obspy(with_arrivals.catalog)[:1])
    station = t.arrivals["azimuth"].to_numpy()
    before = collect(t, None, False, sp_ratios=None)
    assert np.isin(before.observations["azimuth"], station).all()
    ray = (station + 40.0) % 360.0
    t = t.replace(arrivals=t.arrivals.assign(takeoff_azimuth=ray))
    after = collect(t, None, False, sp_ratios=None)
    used = after.observations["azimuth"].to_numpy()
    assert len(used) == len(before.observations) > 0
    assert np.isin(used, ray).all() and not np.isin(used, station).any()


DEPTHS = {
    "fixed at 0": 0.0,
    "fixed at 10 km": 10_000.0,
    "in km": lambda z: z / 1000.0,
    "above the model": -500.0,
}


@pytest.mark.parametrize("depth", DEPTHS.values(), ids=DEPTHS)
def test_depths_that_no_location_found_warn(depth):
    """Fixed depths, and depths in km, give wrong mechanisms of good grades."""
    ds = make_synthetic(
        n_events=12, n_stations=30, mechanism=(20, 50, 0), depth_range=(8000, 14000)
    )
    tables = to_tables(true_origins(ds).catalog)
    located = tables.origins.depth
    moved = tables.origins.assign(depth=depth(located) if callable(depth) else depth)
    args = (ds.inventory, ds.model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        focal_mechanisms(tables, *args)
        # Rounded to a kilometre, they still say about what was found.
        rounded = tables.origins.assign(depth=located.round(-3))
        focal_mechanisms(tables.replace(origins=rounded), *args)
        # The error that such a depth may have shows in the grade instead.
        far = focal_mechanisms(
            tables.replace(origins=moved), *args, depth_uncertainty=5000.0
        )
    with pytest.warns(PoorFitWarning, match="12 event.* in doubt.*depth_unc") as got:
        out = focal_mechanisms(tables.replace(origins=moved), *args)
    assert len(got) == 1
    if depth != 10_000.0:  # (which is about the true depth)
        good = out.focal_mechanisms.quality.isin(["A", "B"]).sum()
        assert good > far.focal_mechanisms.quality.isin(["A", "B"]).sum()


def test_assigned_depths_warn(with_arrivals):
    """A depth of the type "operator assigned" was not found, whatever error
    its origin states (catalogs give some 2 km)."""
    ds = with_arrivals
    tables = to_tables(ds.catalog)
    o = tables.origins
    kinds = np.where(np.arange(len(o)) == 1, "operator assigned", "from location")
    assigned = tables.replace(
        origins=o.assign(depth_type=kinds, depth_uncertainty=1900.0)
    )
    event = re.escape(o.event_id[1])
    match = f"^1 event.* in doubt: {event} \\(.* m, operator assigned\\)"
    with pytest.warns(PoorFitWarning, match=match):
        focal_mechanisms(assigned, ds.inventory, ds.model, n_trials=4)
    # The rays of its arrivals were traced from that depth too.
    with pytest.warns(PoorFitWarning, match="Give .* stations, velocity_models"):
        focal_mechanisms(assigned, n_trials=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        focal_mechanisms(tables, n_trials=4)


def test_one_sided_polarities_warn():
    """All-dilatational polarities (a mine collapse) still give graded
    mechanisms; one warning says what they constrain (Green River case
    study). A double couple gives none."""
    from seis.warnings import PolarityCoverageWarning

    ds = make_synthetic(n_events=3, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PolarityCoverageWarning)
        focal_mechanisms(ds.catalog, ds.inventory, ds.model)
    implosion = to_obspy(ds.catalog)
    for event in implosion:
        for p in event.picks:
            if p.phase_hint == "P":
                p.polarity = "negative"
    with pytest.warns(PolarityCoverageWarning, match="almost all of one sign") as got:
        focal_mechanisms(implosion, ds.inventory, ds.model)
    assert len(got) == 1
    assert re.search(r"\((\d+) of \1 down\)", str(got[0].message))


def test_narrow_takeoff_rings_warn():
    from seis.source.hash.core import _warn_coverage
    from seis.warnings import PolarityCoverageWarning

    out = {
        "status": np.array([0, 0, 1]),
        "event_id": np.array(["a", "b", "c"]),
        "used_event": np.array([0, 0, 0, 1, 1, 1, 2, 2]),
        "used_observation": np.arange(8),
        "used_takeoff": np.array([27.0, 35.0, 30.0, 20.0, 90.0, 140.0, 30, 31]),
    }
    polarity = np.array([1, -1, 1, -1, 1, -1, 1, 1])
    with pytest.warns(PolarityCoverageWarning, match="ring") as got:
        _warn_coverage(out, polarity)
    assert len(got) == 1  # the failed event c is not checked
    assert str(got[0].message).endswith(": a (27-35 deg)")
