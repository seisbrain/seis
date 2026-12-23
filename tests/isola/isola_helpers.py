"""Synthetic ISOLA datasets with a known moment tensor, from a seis.greens
store, and small elementary-seismogram arrays."""

from __future__ import annotations

import functools
import warnings
from types import SimpleNamespace

import numpy as np
import obspy
import pandas as pd
from obspy.core.event import Catalog, Event, Origin, ResourceIdentifier
from seis._seis import isola as _isola

#: A three-layer crust over a half-space, with density and Q.
MODEL = pd.DataFrame(
    {
        "top": [0.0, 3000.0, 25000.0],
        "vp": [5000.0, 6200.0, 7800.0],
        "vs": [2900.0, 3600.0, 4400.0],
        "density": [2500.0, 2800.0, 3300.0],
        "qp": [300.0, 600.0, 1000.0],
        "qs": [150.0, 300.0, 500.0],
    }
)

#: Five stations 30 to 60 km around the epicentre (0, 0).
STATIONS = pd.DataFrame(
    {
        "network": "XX",
        "station": ["A", "B", "C", "D", "E"],
        "latitude": [0.30, -0.20, 0.05, -0.35, 0.40],
        "longitude": [0.10, 0.30, -0.40, -0.15, 0.35],
        "elevation": 0.0,
    }
)

#: The true moment tensor (N·m, QuakeML's order), centroid depth (m) and
#: time after the origin (s).
TRUTH = 1e15 * np.array([0.3, -0.9, 0.6, 0.4, -0.5, 0.2])
TRUE_DEPTH = 8000.0
TRUE_SHIFT = 1.0

#: The trial depths (m) and the sampling rate (Hz).
DEPTHS = np.array([6000.0, 7000.0, 8000.0, 9000.0, 10000.0])
RATE = 2.0

#: The origin time.
T0 = obspy.UTCDateTime(2024, 1, 1)

#: Keywords of a quick catalog run on `dataset()`.
QUICK = dict(
    freqmin=0.02,
    freqmax=0.1,
    trial_depths=DEPTHS,
    window_length=100.0,
    time_shift=(-3.0, 3.0),
    n_bootstrap=3,
    settings={"datum": 0.0, "n_samples": 100},
)


def quick(**kw) -> dict:
    """`QUICK` with ``kw``, its ``settings`` added to those there."""
    settings = QUICK["settings"] | kw.pop("settings", {})
    return QUICK | kw | {"settings": settings}


@functools.cache
def store():
    """A hspec96 store of `MODEL` at the stations' distances, and 1.5 km
    nearer and farther (for trial grids)."""
    from seis import greens
    from seis.core.geo import gps2dist_azimuth

    dist = gps2dist_azimuth(
        0.0, 0.0, STATIONS["latitude"].to_numpy(), STATIONS["longitude"].to_numpy()
    )[0]
    return greens.hspec96.compute(
        MODEL,
        source_depths=DEPTHS,
        distances=np.unique(np.r_[dist, dist.min() - 1500.0, dist.max() + 1500.0]),
        sampling_rate=RATE,
        duration=150.0,
    )


def records(
    tensor=TRUTH, depth=TRUE_DEPTH, shift=TRUE_SHIFT, stations=STATIONS, **time_function
):
    """Velocity records of a source at the epicentre, padded with zeros to
    start 20 s before `T0`; ``time_function``: `seis.greens.source()`'s
    ``source_time_function`` and ``duration`` (a step by default)."""
    from seis import greens

    src = greens.source(
        0.0, 0.0, depth, T0 + shift, moment_tensor=tensor, **time_function
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spool = greens.seismograms(
            store(), src, stations, quantity="velocity", sampling_rate=RATE, datum=0.0
        )
    return spool.to_obspy().trim(T0 - 20, T0 + 200, pad=True, fill_value=0.0)


def catalog(n_events: int = 1) -> Catalog:
    """Events at the epicentre and `TRUE_DEPTH`, origin time `T0`."""
    return Catalog(
        [
            Event(
                resource_id=ResourceIdentifier(f"smi:local/isola-test/{i}"),
                origins=[
                    Origin(latitude=0.0, longitude=0.0, depth=TRUE_DEPTH, time=T0)
                ],
            )
            for i in range(n_events)
        ]
    )


@functools.cache
def dataset() -> SimpleNamespace:
    """The catalog, stations, store and stream of one synthetic event."""
    return SimpleNamespace(
        input=catalog(),
        inventory=STATIONS,
        store=store(),
        stream=records(),
        truth=TRUTH,
    )


def solve(
    data,
    elementary,
    *,
    sampling_rate,
    freqmin,
    freqmax,
    weights=None,
    distance=None,
    noise=None,
    n_points=None,
    chunk_points=None,
    **params,
) -> dict:
    """The binding's search with ``elementary`` as an array or a callable, one
    band for all stations or one each, weights of 1 and distances of 0."""
    ns = len(data)
    if not callable(elementary):
        g, elementary = elementary, lambda start, stop: g[start:stop]
        n_points = len(g)
    return _isola.moment_tensors(
        data,
        elementary,
        np.ones((ns, 3)) if weights is None else weights,
        *(
            np.full(ns, f) if np.ndim(f) == 0 else np.array(f)
            for f in (freqmin, freqmax)
        ),
        sampling_rate,
        np.zeros(ns) if distance is None else np.array(distance),
        n_points=n_points,
        chunk_points=chunk_points or max(n_points, 1),
        noise=noise,
        **params,
    )


def elementary_arrays(n_points=3, n_stations=4, n=200, seed=0):
    """Elementary seismograms (point, station, 3, 6, time) of smooth random
    pulses, differing between trial sources."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    g = np.zeros((n_points, n_stations, 3, 6, n))
    for idx in np.ndindex(n_points, n_stations, 3, 6):
        centre = rng.uniform(0.2, 0.6) * n
        width = rng.uniform(4, 12)
        g[idx] = rng.normal() * np.exp(-0.5 * ((t - centre) / width) ** 2)
    return g


def synthetic_data(g, point, tensor, shift=0):
    """Records of ``tensor`` at trial source ``point``, ``shift`` samples
    late."""
    d = np.einsum("scet,e->sct", g[point], tensor)
    return np.roll(d, shift, axis=-1)


__all__ = [
    "DEPTHS",
    "MODEL",
    "QUICK",
    "RATE",
    "STATIONS",
    "T0",
    "TRUE_DEPTH",
    "TRUE_SHIFT",
    "TRUTH",
    "catalog",
    "dataset",
    "elementary_arrays",
    "quick",
    "records",
    "solve",
    "store",
    "synthetic_data",
]
