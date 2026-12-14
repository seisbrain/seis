"""Shared data of the HypoDD tests (cached; the test modules wrap them in
fixtures)."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
from obspy.core.event import Arrival, Origin

from aseis.hypodd._catalog import catalog_picks, collect
from aseis.testing import make_synthetic_dataset

#: Marks tests that take minutes; they run with ``ASEIS_SLOW_TESTS=1``.
slow = pytest.mark.skipif(
    os.environ.get("ASEIS_SLOW_TESTS", "") in ("", "0"),
    reason="slow test (set ASEIS_SLOW_TESTS=1)",
)

#: ph2dt and hypoDD parameters for the small synthetic catalogs.
SMALL = dict(min_links=2, min_observations=4, min_obs_ct=4, max_distance=200.0)


def relative(catalog, truth):
    """Horizontal (m) and vertical (m) errors of the preferred origins
    relative to the truth, with the mean error removed (double-difference
    locations are relative)."""
    lat0 = np.radians(truth["latitude"].mean())
    rows = []
    for event, (_, t) in zip(catalog, truth.iterrows(), strict=True):
        o = event.preferred_origin()
        rows.append(
            (
                (o.longitude - t.longitude) * 111195.0 * np.cos(lat0),
                (o.latitude - t.latitude) * 111195.0,
                o.depth - t.depth_km * 1000.0,
            )
        )
    d = np.array(rows)
    assert np.isfinite(d).all()
    d -= d.mean(axis=0)
    return np.hypot(d[:, 0], d[:, 1]), d[:, 2]


@cache
def exact_dataset():
    """Twelve events with exact picks."""
    return make_synthetic_dataset(n_events=12, seed=3)


@cache
def noisy_dataset():
    """Twelve events with 10 ms pick noise."""
    return make_synthetic_dataset(n_events=12, pick_noise=0.01, seed=3)


@cache
def synthetic_arrays():
    """Event, station and pick columns of :func:`exact_dataset`, and the
    picks' rows."""
    dataset = exact_dataset()
    inputs = collect(dataset.catalog, dataset.inventory, dataset.model)
    picks, rows = catalog_picks(inputs)
    return inputs, picks, rows


#: Arrival weights of :func:`with_arrivals`, by pick: ph2dt's flag of a
#: pick to use always (negative, one so small that four decimals would
#: print it as -0.0000) among ordinary weights.
ARRIVAL_WEIGHTS = (1.0, 0.5, 0.25, 0.8, -0.3, 1.0, 0.6, -0.00001)


def with_arrivals(dataset):
    """
    ``dataset`` with arrivals on the reference (preferred) origin of each
    event: one per pick, weighted by :data:`ARRIVAL_WEIGHTS` in turn
    (shifted by one per event, so that the two picks of a pair differ), and
    every third pick also named by an earlier arrival of another weight
    and phase (the last arrival of a pick counts). Every seventh pick has
    no phase hint, so its phase is that of its last arrival. A second,
    later origin (not preferred) has arrivals of weight 0 for every pick,
    which must not be read.
    """
    catalog = dataset.catalog.copy()
    k = 0
    for e, event in enumerate(catalog):
        origin = event.preferred_origin()
        decoy = Origin(
            time=origin.time, latitude=origin.latitude, longitude=origin.longitude
        )
        decoy.depth = origin.depth
        for pick in event.picks:
            phase = pick.phase_hint
            if k % 3 == 0:
                origin.arrivals.append(
                    Arrival(
                        pick_id=pick.resource_id,
                        phase="S" if phase == "P" else "P",
                        time_weight=0.05,
                    )
                )
            if k % 7 == 0:
                pick.phase_hint = None
            origin.arrivals.append(
                Arrival(
                    pick_id=pick.resource_id,
                    phase=phase,
                    time_weight=ARRIVAL_WEIGHTS[(k + e) % len(ARRIVAL_WEIGHTS)],
                )
            )
            decoy.arrivals.append(Arrival(pick_id=pick.resource_id, time_weight=0.0))
            k += 1
        event.origins.append(decoy)
    return replace(dataset, catalog=catalog)
