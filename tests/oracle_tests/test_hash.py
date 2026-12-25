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
from shared import make_synthetic, requires_reference, rotation

import seis.io as sio
from seis.core import to_catalog
from seis.source import double_couple_tensor
from seis.source.hash import focal_mechanisms, legacy
from seis.source.hash import io as hio
from seis.source.hash.core import engine
from seis.test.reference.hash import focal_mechanisms as reference

pytestmark = requires_reference("hash_seis")

MECHANISM = (120.0, 50.0, -60.0)
VENDOR = Path(__file__).parents[2] / "vendor" / "hash"


@pytest.fixture(scope="module")
def dataset():
    ds = make_synthetic(
        n_events=24,
        n_stations=24,
        mechanism=MECHANISM,
        station_radius=50000.0,
        depth_min=4000.0,
        depth_max=18000.0,
        seed=11,
    )
    return add_arrivals(true_origins(ds))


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
        new = summary(legacy.focal_mechanisms(ds.catalog, **kw).catalog)
    return ref, new


def test_the_oracle_takes_the_options_of_the_port(dataset, monkeypatch):
    """The oracle's options and settings have the port's names and defaults,
    and reach hash_seis."""
    port = inspect.signature(focal_mechanisms).parameters
    ref = inspect.signature(reference).parameters
    assert set(port) - set(ref) == {"seed"}
    assert all(ref[name].default == port[name].default for name in set(port) - {"seed"})
    mod = importlib.import_module("seis.test.reference.hash.core")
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
    assert seen["control"] == "8 90 60 5.0 30 500 0.1 120.0 45.0 0.1"
    assert (seen["sp_noise"], seen["azimuth_uncertainty"]) == (0.3, 5.0)
    # The uncertainties too: the catalog's own, and values for missing ones.
    assert seen["takeoff_sigma"] == {10.0, 3.0}
    reference(
        cat,
        min_picks=7,
        max_azimuthal_gap=80.0,
        max_takeoff_gap=50.0,
        n_trials=9,
        bad_fraction=0.2,
        max_station_distance=110000.0,
        settings={
            "dang": 4.0,
            "cangle": 40.0,
            "prob_max": 0.2,
            "qbadfac": 0.4,
            "sazi": 3.0,
            "sthe": 7.0,
        },
    )
    assert seen["control"] == "7 80 50 4.0 9 500 0.2 110.0 40.0 0.2"
    assert (seen["sp_noise"], seen["azimuth_uncertainty"]) == (0.4, 3.0)
    assert seen["takeoff_sigma"] == {7.0}
    models = (dataset.inventory, dataset.model)
    reference(cat, *models)
    assert seen["depth_error"] == [1000.0, 300.0]
    reference(cat, *models, depth_uncertainty=2000.0)
    assert seen["depth_error"] == [2000.0, 2000.0]
    with pytest.raises(ValueError, match="whole degrees"):
        reference(cat, max_azimuthal_gap=80.5)
    with pytest.raises(ValueError, match="'nmax0' has no effect"):
        reference(cat, settings={"nmax0": 100})


@pytest.mark.parametrize("mode", ["rays", "tables", "gradients", "sp_ratios"])
def test_single_trial_matches(dataset, mode):
    """
    With one trial nothing is random but the sample of 500 (HASH's
    ``nmax0``) of an event with more acceptable mechanisms: the same
    observations, gaps, grades and (to single precision) mechanisms, from
    the arrivals' rays, from takeoff tables of layers and of one of HASH's
    own files, whose points have gradients between them, and from tables
    with S/P ratios. The oracle must use the S/P ratios of every event, not
    only the first (PORTING.md, deviation 20).
    """
    kw = dict(n_trials=1)
    if mode != "rays":
        kw.update(stations=dataset.inventory, velocity_model=dataset.model)
    if mode == "gradients":
        file = VENDOR / "vz.socal"
        kw["velocity_model"] = sio.read_velocity_model(file, "hash.velocity")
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
    # across the limit. Measured: 2 (given rays), 4 (tables), 4 (gradients)
    # and 8 (S/P ratios) of 24 events above 0.1 degree, at most 0.7, 2.5, 0.7
    # and 0.6 degrees; the median is below 0.01 degree. An oracle that ignores
    # the S/P ratios after the first event gives a median of 3 degrees, and
    # gradients cut into layers of 250 m, as seis took them before, one of 0.6.
    assert np.median(rot) < 0.02
    assert sum(r > 0.1 for r in rot) <= (10 if mode == "sp_ratios" else 5)
    assert max(rot) < 5.0


@pytest.mark.parametrize("port", [focal_mechanisms, legacy.focal_mechanisms])
def test_monte_carlo_accuracy_matches(dataset, port):
    """
    With 30 trials the programs draw different random numbers: compare how
    far each is from the true mechanism over 24 events.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = dict(stations=dataset.inventory, velocity_model=dataset.model)
        ref = summary(reference(dataset.catalog, **kw))
        runs = [summary(port(dataset.catalog, seed=s, **kw).catalog) for s in range(2)]
    err_ref = [rotation(r[0], MECHANISM) for r in ref if r]
    err_new = [rotation(r[0], MECHANISM) for new in runs for r in new if r]
    assert len(err_ref) >= 20 and len(err_new) >= 40
    # Mean error to the truth at most 3 degrees above the original's
    # (measured: original 18.3, rewrite 17.2 to 18.6 over four seeds).
    assert np.mean(err_new) < np.mean(err_ref) + 3.0
    grade = lambda s: np.mean([ord(r[1]) - ord("A") for r in s if r])  # noqa: E731
    if port is legacy.focal_mechanisms:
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
        a = summary(reference(dataset.catalog, velocity_model=dataset.model, **kw))
        b = summary(
            reference(raised, velocity_model=shifted(dataset.model, -2000.0), **kw)
        )
    assert sum(r is not None for r in a) >= 20
    assert a == b
    with pytest.raises(ValueError, match="same surface depth"):
        reference(
            dataset.catalog,
            velocity_model=[dataset.model, shifted(dataset.model, -2000.0)],
            **kw,
        )


def test_example1_from_the_files():
    """HASH's example 1 (hash_driver1, example1.inp) from its input files,
    read with seis.source.hash.io, against the vendored example1.out: the
    polarity counts exactly, and the preferred mechanisms within the
    Monte-Carlo noise of the two random generators (as test_mc's tolerance:
    median rotation at most 10 degrees, at most 2 of 24 events beyond 25).
    Both with the file's own uncertainties and through the function."""
    events, picks = hio.read_fpfit_phase(VENDOR / "north1.phase")
    picks = hio.apply_reversals(
        picks, events, hio.read_reversals(VENDOR / "scsn.reverse")
    )
    polarity = picks["polarity"].map({"positive": 1, "negative": -1})
    picks = picks.assign(polarity=polarity)[polarity.notna() & (picks["weight"] <= 1)]
    counts = picks.groupby("event_id", sort=False).size()
    counts = counts.reindex(events["event_id"], fill_value=0)
    out = engine(
        picks["azimuth"].to_numpy() % 360.0,
        picks["epicentral_distance"].to_numpy(),
        picks["polarity"].to_numpy(np.int64),
        (picks["onset"] == "impulsive").to_numpy(),
        np.concatenate([[0], np.cumsum(counts.to_numpy())]),
        takeoff=picks["takeoff_angle"].to_numpy(),
        # blank uncertainties: no perturbation, as in HASH
        azimuth_sigma=picks["azimuth_uncertainty"].fillna(0.0).to_numpy(),
        takeoff_sigma=picks["takeoff_angle_uncertainty"].fillna(0.0).to_numpy(),
        # example1.inp
        min_picks=8,
        max_azimuthal_gap=90,
        max_takeoff_gap=60,
        dang=5,
        n_trials=30,
        bad_fraction=0.1,
        max_station_distance=120000.0,
        cangle=45,
        prob_max=0.25,
        legacy_hash_v12=True,
    )
    # and through the function: the rays then vary by its defaults, 5 degrees in
    # azimuth, where the file has 1 or none
    tables = sio.read_events(VENDOR / "north1.phase", "hash.fpfit_phase")
    fixed = hio.apply_reversals(
        tables.picks, tables.origins, hio.read_reversals(VENDOR / "scsn.reverse")
    )
    catalog = legacy.focal_mechanisms(
        tables.replace(picks=fixed), settings={"prob_max": 0.25}
    ).catalog
    best = catalog.focal_mechanisms.query("preferred").set_index("event_id")
    rows = [line.split() for line in (VENDOR / "example1.out").read_text().splitlines()]
    ref = pd.DataFrame(
        [(r[0], *map(float, r[21:24]), int(r[26])) for r in rows],
        columns=["event_id", "strike", "dip", "rake", "n_polarities"],
    ).drop_duplicates("event_id")
    assert list(ref["event_id"]) == list(events["event_id"])
    assert list(ref["n_polarities"]) == list(out["n_polarities"])
    first = np.searchsorted(out["solution_event"], np.arange(len(ref)))
    assert out["solution_event"][first].tolist() == list(range(len(ref)))
    best = best.loc[ref["event_id"]]
    # HASH counts a station of event 3150947 twice, whose card is there twice
    twice = picks.duplicated(["event_id", "network", "station"])
    twice = (
        picks["event_id"][twice].value_counts().reindex(ref["event_id"], fill_value=0)
    )
    assert twice.sum() == 1
    counts = ref["n_polarities"].to_numpy() - twice.to_numpy()
    assert counts.tolist() == best["station_polarity_count"].tolist()
    same = [out[name][first] for name in ("strike", "dip", "rake")]
    varied = [best[f"{name}_1"] for name in ("strike", "dip", "rake")]
    for planes in (same, varied):
        angles = [
            rotation((r.strike, r.dip, r.rake), plane)
            for r, plane in zip(
                ref.itertuples(), zip(*planes, strict=True), strict=True
            )
        ]
        assert np.median(angles) <= 10.0, angles
        assert sum(a > 25.0 for a in angles) <= 2, angles
