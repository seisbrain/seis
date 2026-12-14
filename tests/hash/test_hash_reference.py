"""The rewrite against the original HASH (``aseis.reference.hash``)."""

from __future__ import annotations

import importlib
import inspect
import warnings

import numpy as np
import pytest
from conftest import requires_reference
from hash_helpers import add_arrivals, preferred, rotation, shifted, true_origins
from obspy.core.event import OriginUncertainty

from aseis.core.params import Defaults
from aseis.hash import DEFAULTS, focal_mechanisms
from aseis.reference.hash import focal_mechanisms as reference
from aseis.testing import make_synthetic_dataset

pytestmark = requires_reference("hash_aseis")

MECHANISM = (120.0, 50.0, -60.0)


@pytest.fixture(scope="module")
def dataset():
    ds = make_synthetic_dataset(
        n_events=24,
        n_stations=24,
        mechanism=MECHANISM,
        station_radius_km=50.0,
        depth_range_km=(4.0, 18.0),
        seed=11,
    )
    ds = add_arrivals(true_origins(ds))
    # Written to HASH's input (which does not use it).
    for event in ds.catalog:
        event.preferred_origin().origin_uncertainty = OriginUncertainty(
            horizontal_uncertainty=500.0
        )
    return ds


def summary(cat):
    """Per event: (strike, dip, rake), quality, polarity count, gap,
    probability; None without a mechanism."""
    out = []
    for event in cat:
        fm = event.preferred_focal_mechanism()
        if fm is None:
            out.append(None)
            continue
        text = fm.comments[0].text
        quality = text.split()[2].rstrip(";")
        prob = float(text.split("probability ")[1].split(";")[0])
        out.append(
            (
                preferred(event),
                quality,
                fm.station_polarity_count,
                fm.azimuthal_gap,
                prob,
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
    """The oracle's defaults are the port's: aseis.hash.DEFAULTS."""
    port = inspect.signature(focal_mechanisms).parameters
    ref = inspect.signature(reference).parameters
    shared = set(port) & set(ref)
    assert {"n_trials", "azimuth_uncertainty", "takeoff_uncertainty"} <= shared
    assert all(ref[name].default == port[name].default for name in shared)
    # Changed defaults reach hash_aseis.
    mod = importlib.import_module("aseis.reference.hash.core")
    changed = dict(
        min_observations=7,
        max_azimuthal_gap=80.0,
        max_takeoff_gap=50.0,
        grid_spacing=4.0,
        n_trials=9,
        bad_fraction=0.2,
        max_distance=110.0,
        cutoff_angle=40.0,
        min_multiple_probability=0.2,
        sp_noise=0.4,
        azimuth_uncertainty=3.0,
        takeoff_uncertainty=6.0,
        depth_uncertainty=2.5,
    )
    monkeypatch.setattr(mod, "DEFAULTS", Defaults({**DEFAULTS, **changed}))
    seen = {}

    def spy(inputs, *args, **kw):
        seen.update(kw, takeoff_sigma=set(inputs.observations["takeoff_sigma"]))
        return []

    monkeypatch.setattr(mod, "_run", spy)
    cat = dataset.catalog.copy()[:1]
    for arrival in cat[0].preferred_origin().arrivals:
        arrival.takeoff_angle_errors.uncertainty = None
    reference(cat)
    assert seen["control"] == "7 80 50 4.0 9 500 0.2 110.0 40.0 0.2"
    assert (seen["sp_noise"], seen["azimuth_uncertainty"]) == (0.4, 3.0)
    assert seen["depth_uncertainty"] == 2.5
    assert seen["takeoff_sigma"] == {6.0}
    with pytest.raises(ValueError, match="whole degrees"):
        reference(cat, max_azimuthal_gap=80.5)


@pytest.mark.parametrize("tables", [False, True])
def test_single_trial_matches(dataset, tables):
    """
    With one trial nothing is random: the same observations, gaps, grades
    and (to single precision) mechanisms.
    """
    kw = dict(n_trials=1)
    if tables:
        kw.update(stations=dataset.inventory, velocity_models=dataset.model)
    ref, new = run_both(dataset, **kw)
    assert sum(r is not None for r in ref) >= 20
    rot = []
    for r, n in zip(ref, new, strict=True):
        assert (r is None) == (n is None)
        if r is None:
            continue
        assert n[1:4] == r[1:4]
        assert n[4] == pytest.approx(r[4], abs=0.01)
        rot.append(rotation(r[0], n[0]))
    # Single versus double precision in the search and the averaging
    # (diff_search.rs measures at most 1 degree for identical acceptable
    # sets). Table angles differ by about 0.01 degree, which moves rays
    # near a nodal plane across it for a few grid mechanisms, changing the
    # acceptable set and moving the average by a few degrees. Measured: 2
    # (given rays) and 4 (tables) of 24 events above 0.1 degree, at most
    # 0.7 and 2.5 degrees; the median is below 0.01 degree.
    assert np.median(rot) < 0.02
    assert sum(r > 0.1 for r in rot) <= 5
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
    rewrite: raising the model's surface and every source by 2 km changes
    nothing. Models with different surfaces cannot be given to HASH.
    """
    raised = dataset.catalog.copy()
    for event in raised:
        event.preferred_origin().depth -= 2000.0
    kw = dict(stations=dataset.inventory, n_trials=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = summary(reference(dataset.catalog, velocity_models=dataset.model, **kw))
        b = summary(
            reference(raised, velocity_models=shifted(dataset.model, -2.0), **kw)
        )
    assert sum(r is not None for r in a) >= 20
    assert a == b
    with pytest.raises(ValueError, match="same surface depth"):
        reference(
            dataset.catalog,
            velocity_models=[dataset.model, shifted(dataset.model, -2.0)],
            **kw,
        )
