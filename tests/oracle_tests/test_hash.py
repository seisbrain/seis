"""The rewrite against the original HASH (``seis.test.reference.hash``)."""

from __future__ import annotations

import importlib
import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hash_helpers import (
    add_arrivals,
    preferred,
    shifted,
    sp_ratios,
    true_origins,
)
from obspy.core.event import OriginUncertainty
from shared import make_synthetic, requires_reference, rotation

from seis.core import to_catalog
from seis.core._params import Defaults
from seis.source import double_couple_tensor
from seis.source.hash import DEFAULTS, focal_mechanisms, focal_mechanisms_arrays
from seis.source.hash import io as hio
from seis.test.reference.hash import focal_mechanisms as reference

pytestmark = requires_reference("hash_seis")

MECHANISM = (120.0, 50.0, -60.0)


@pytest.fixture(scope="module")
def dataset():
    ds = make_synthetic(
        n_events=24,
        n_stations=24,
        mechanism=MECHANISM,
        station_radius=50000.0,
        depth_range=(4000.0, 18000.0),
        seed=11,
    )
    ds = add_arrivals(true_origins(ds))
    # Written to HASH's input (which does not use it).
    ds.catalog = to_catalog(ds.catalog)
    for event in ds.catalog:
        event.preferred_origin().origin_uncertainty = OriginUncertainty(
            horizontal_uncertainty=500.0
        )
    return ds


def summary(cat):
    """Per event: (strike, dip, rake), quality, polarity count, gap,
    probability, number of acceptable mechanisms; None without a
    mechanism."""
    out = []
    for event in cat:
        fm = event.preferred_focal_mechanism()
        if fm is None:
            out.append(None)
            continue
        text = fm.comments[0].text
        quality = text.split()[2].rstrip(";")
        prob = float(text.split("probability ")[1].split(";")[0])
        n_acceptable = int(text.split("acceptable mechanisms ")[1].split(";")[0])
        out.append(
            (
                preferred(event),
                quality,
                fm.station_polarity_count,
                fm.azimuthal_gap,
                prob,
                n_acceptable,
            )
        )
    return out


def run_both(ds, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = summary(reference(ds.catalog, **kw))
        new = summary(focal_mechanisms(ds.catalog, legacy_hash_v12=True, **kw))
    return ref, new


def test_defaults_come_from_the_port(dataset, monkeypatch):
    """The oracle's defaults are the port's: seis.source.hash.DEFAULTS."""
    port = inspect.signature(focal_mechanisms).parameters
    ref = inspect.signature(reference).parameters
    shared = set(port) & set(ref)
    assert {"n_trials", "azimuth_uncertainty", "takeoff_uncertainty"} <= shared
    assert all(ref[name].default == port[name].default for name in shared)
    # Changed defaults reach hash_seis.
    mod = importlib.import_module("seis.test.reference.hash.core")
    changed = dict(
        min_observations=7,
        max_azimuthal_gap=80.0,
        max_takeoff_gap=50.0,
        grid_spacing=4.0,
        n_trials=9,
        bad_fraction=0.2,
        max_station_distance=110000.0,
        cutoff_angle=40.0,
        min_multiple_probability=0.2,
        sp_noise=0.4,
        azimuth_uncertainty=3.0,
    )
    monkeypatch.setattr(mod, "DEFAULTS", Defaults({**DEFAULTS, **changed}))
    seen = {}

    def spy(inputs, *args, **kw):
        seen.update(kw, takeoff_sigma=set(inputs.observations["takeoff_sigma"]))
        seen["depth_error"] = inputs.events["depth_error"].tolist()
        return []

    monkeypatch.setattr(mod, "_run", spy)
    cat = to_catalog(dataset.catalog)[:2]
    for event, error in zip(cat, (None, 300.0), strict=True):
        origin = event.preferred_origin()
        origin.depth_errors.uncertainty = error
        for arrival in origin.arrivals:
            arrival.takeoff_angle_errors.uncertainty = error and 3.0
    reference(cat)
    # max_station_distance in HASH's km
    assert seen["control"] == "7 80 50 4.0 9 500 0.2 110.0 40.0 0.2"
    assert (seen["sp_noise"], seen["azimuth_uncertainty"]) == (0.4, 3.0)
    # The uncertainties too: the catalog's own, and values for missing ones.
    assert seen["takeoff_sigma"] == {10.0, 3.0}
    assert seen["depth_error"] == [1000.0, 300.0]
    reference(cat, takeoff_uncertainty=7.0, depth_uncertainty=2000.0)
    assert seen["takeoff_sigma"] == {7.0}
    assert seen["depth_error"] == [2000.0, 2000.0]
    with pytest.raises(ValueError, match="whole degrees"):
        reference(cat, max_azimuthal_gap=80.5)


@pytest.mark.parametrize("mode", ["rays", "tables", "sp_ratios"])
def test_single_trial_matches(dataset, mode):
    """
    With one trial nothing is random but the sample of 500 (HASH's
    ``nmax0``) of an event with more acceptable mechanisms: the same
    observations, gaps, grades and (to single precision) mechanisms, from
    the arrivals' rays, from takeoff tables, and from tables with S/P
    ratios. The oracle must use the S/P ratios of every event, not only the
    first (PORTING.md, deviation 20).
    """
    kw = dict(n_trials=1)
    if mode != "rays":
        kw.update(stations=dataset.inventory, velocity_models=dataset.model)
    if mode == "sp_ratios":
        kw.update(sp_ratios=sp_ratios(dataset, double_couple_tensor(*MECHANISM, 1.0)))
    ref, new = run_both(dataset, **kw)
    assert sum(r is not None for r in ref) >= 20
    rot = []
    for r, n in zip(ref, new, strict=True):
        assert (r is None) == (n is None)
        if r is None:
            continue
        assert n[1:4] == r[1:4]
        # Probability: printed to 0.01; of a random sample of 500 (HASH's
        # nmax0) when more are acceptable, each program drawing its own.
        # Measured on the one such event here (609 acceptable), over 20
        # random realizations each: the original gives 0.67 to 0.70 (its
        # global rand(0) stream moved on by copies of the event before it),
        # seis 0.67 to 0.70 (seeds 0-19), so 0.03 between two runs of the
        # original itself, plus the 0.01 of printing.
        tol = 0.01 if n[5] <= 500 else 0.04  # (the original prints at most 500)
        if mode == "sp_ratios":
            # Some acceptable sets differ by a few mechanisms (below), which
            # moves the probabilities too: measured at most 0.01 (sets
            # differing by up to 5 of about 120 mechanisms), on top of the
            # 0.01 of printing. An empirical allowance, not a bound.
            tol += 0.01
        assert n[4] == pytest.approx(r[4], abs=tol)
        rot.append(rotation(r[0], n[0]))
    # Single versus double precision in the search and the averaging
    # (diff_search.rs measures at most 1 degree for identical acceptable
    # sets). Table angles differ by about 0.01 degree, which moves rays
    # near a nodal plane across it for a few grid mechanisms, changing the
    # acceptable set and moving the average by a few degrees. With S/P
    # ratios, the single-precision lookups of FOCALAMP_MC's ratio table and
    # its nodal entries (deviation 7) also move a few summed ratio misfits
    # across the limit. Measured: 2 (given rays), 4 (tables) and 8 (S/P
    # ratios) of 24 events above 0.1 degree, at most 0.7, 2.5 and 0.6
    # degrees; the median is below 0.01 degree. An oracle that ignores the
    # S/P ratios after the first event gives a median of 3 degrees.
    assert np.median(rot) < 0.02
    assert sum(r > 0.1 for r in rot) <= (10 if mode == "sp_ratios" else 5)
    assert max(rot) < 5.0


@pytest.mark.parametrize("legacy", [False, True])
def test_monte_carlo_accuracy_matches(dataset, legacy):
    """
    With 30 trials the programs draw different random numbers: compare how
    far each is from the true mechanism over 24 events.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = dict(stations=dataset.inventory, velocity_models=dataset.model)
        ref = summary(reference(dataset.catalog, **kw))
        runs = [
            summary(
                focal_mechanisms(dataset.catalog, seed=s, legacy_hash_v12=legacy, **kw)
            )
            for s in range(2)
        ]
    err_ref = [rotation(r[0], MECHANISM) for r in ref if r]
    err_new = [rotation(r[0], MECHANISM) for new in runs for r in new if r]
    assert len(err_ref) >= 20 and len(err_new) >= 40
    # Mean error to the truth at most 3 degrees above the original's
    # (measured: original 18.3, rewrite 17.2 to 18.6 over four seeds).
    assert np.mean(err_new) < np.mean(err_ref) + 3.0
    grade = lambda s: np.mean([ord(r[1]) - ord("A") for r in s if r])  # noqa: E731
    if legacy:
        # Same grades on average (measured 0.83 for both; 0.79 to 0.83).
        assert abs(grade(runs[0]) - grade(ref)) < 0.2
    else:
        # The fixed misfit is that of the preferred mechanism, not of the
        # mechanism HASH v1.2 evaluates by mistake, so it is smaller and
        # the grades better (measured 0.54 to 0.62 against 0.83).
        assert grade(runs[0]) <= grade(ref)


def test_depths_below_sea_level(dataset):
    """
    The reference reads model and origin depths below sea level like the
    rewrite: raising the model's surface and every source by 2000 m changes
    nothing. Models with different surfaces cannot be given to HASH.
    """
    raised = to_catalog(dataset.catalog)
    for event in raised:
        event.preferred_origin().depth -= 2000.0
    kw = dict(stations=dataset.inventory, n_trials=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = summary(reference(dataset.catalog, velocity_models=dataset.model, **kw))
        b = summary(
            reference(raised, velocity_models=shifted(dataset.model, -2000.0), **kw)
        )
    assert sum(r is not None for r in a) >= 20
    assert a == b
    with pytest.raises(ValueError, match="same surface depth"):
        reference(
            dataset.catalog,
            velocity_models=[dataset.model, shifted(dataset.model, -2000.0)],
            **kw,
        )


def test_example1_from_the_files():
    """HASH's example 1 (hash_driver1, example1.inp) from its input files,
    read with seis.source.hash.io, against the vendored example1.out: the
    polarity counts exactly, and the preferred mechanisms within the
    Monte-Carlo noise of the two random generators (as test_mc's tolerance:
    median rotation at most 10 degrees, at most 2 of 24 events beyond 25)."""
    vendor = Path(__file__).parents[2] / "vendor" / "hash"
    events, picks = hio.read_fpfit_phase(vendor / "north1.phase")
    picks = hio.apply_reversals(
        picks, events, hio.read_reversals(vendor / "scsn.reverse")
    )
    polarity = picks["polarity"].map({"positive": 1, "negative": -1})
    picks = picks.assign(polarity=polarity)[polarity.notna() & (picks["weight"] <= 1)]
    counts = picks.groupby("event_id", sort=False).size()
    counts = counts.reindex(events["event_id"], fill_value=0)
    out = focal_mechanisms_arrays(
        picks["azimuth"].to_numpy() % 360.0,
        picks["epicentral_distance"].to_numpy(),
        picks["polarity"].to_numpy(np.int64),
        (picks["onset"] == "impulsive").to_numpy(),
        np.concatenate([[0], np.cumsum(counts.to_numpy())]),
        takeoff=picks["takeoff"].to_numpy(),
        # blank uncertainties: no perturbation, as in HASH
        azimuth_sigma=picks["azimuth_uncertainty"].fillna(0.0).to_numpy(),
        takeoff_sigma=picks["takeoff_uncertainty"].fillna(0.0).to_numpy(),
        event_id=events["event_id"].to_numpy(),
        # example1.inp; maxout is max_output (nmax0, 500, is max_mechanisms)
        min_observations=8,
        max_azimuthal_gap=90,
        max_takeoff_gap=60,
        grid_spacing=5,
        n_trials=30,
        max_output=300,
        bad_fraction=0.1,
        max_station_distance=120000.0,
        cutoff_angle=45,
        min_multiple_probability=0.25,
        legacy_hash_v12=True,
    )
    rows = [line.split() for line in (vendor / "example1.out").read_text().splitlines()]
    ref = pd.DataFrame(
        [(r[0], *map(float, r[21:24]), int(r[26])) for r in rows],
        columns=["event_id", "strike", "dip", "rake", "n_polarities"],
    ).drop_duplicates("event_id")
    assert list(ref["event_id"]) == list(out["event_id"])
    assert list(ref["n_polarities"]) == list(out["n_polarities"])
    first = np.searchsorted(out["solution_event"], np.arange(len(ref)))
    angles = [
        rotation(
            (r.strike, r.dip, r.rake),
            (out["strike"][i], out["dip"][i], out["rake"][i]),
        )
        for r, i in zip(ref.itertuples(), first, strict=True)
    ]
    assert np.median(angles) <= 10.0, angles
    assert sum(a > 25.0 for a in angles) <= 2, angles
