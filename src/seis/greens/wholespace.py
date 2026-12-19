"""
The whole space: the exact response of a homogeneous, isotropic,
unbounded elastic medium to point forces and moment tensors (Aki and
Richards, 2002, eqs. 4.23 and 4.29), as a `seis.greens.Store`.

The near-, intermediate- and far-field terms are all kept, for a step
source; each sample is a mean of the response over the sampling interval
on either side of it, weighted by a triangle, so the impulses of the far
field keep their area and their time, and every trace reaches its exact
static displacement within its window. It is the exact oracle of the
other engines.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from seis.citations import cite
from seis.greens._engine import rate_groups
from seis.greens._store import FORCE_COMPONENTS, MOMENT_COMPONENTS, Store, layered_block

__all__ = ["ENGINE", "compute", "compute_arrays"]

#: The engine name in a store's manifest.
ENGINE = "wholespace"

#: Part of a store's id: raised when the same inputs give other samples. 2:
#: triangle-weighted means (stores without a version hold interval means).
ENGINE_VERSION = "2"

#: The default ``max_frequency`` as a fraction of the sampling rate: the
#: triangle-weighted mean of a sample attenuates it by 3.2% on average.
MAX_FREQUENCY_FRACTION = 0.1

#: Samples (of the store's coarsest rate) from each trace's first sample to
#: its P arrival.
LEAD_SAMPLES = 2


def _axis(values, name: str) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if arr.ndim != 1 or not len(arr):
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    return arr


@cite("aki2002")
def compute_arrays(
    *,
    vp: float,
    vs: float,
    density: float,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float,
    duration: float | None = None,
    components=None,
    lead: float | None = None,
) -> dict:
    """
    Compute the basis traces of a whole space at one sampling rate.

    Parameters
    ----------
    vp, vs : float
        P and S velocities (m/s); vp must exceed vs·√(4/3).
    density : float
        Density (kg/m³).
    source_depths, distances : array_like of float
        The grid (m), each strictly increasing; distances horizontal.
    receiver_depths : array_like of float, optional
        Receiver depths (m); ``[0.0]`` if None.
    sampling_rate : float
        Hz.
    duration : float, optional
        Length of every trace (s); the shortest that reaches every
        static displacement if None (``ValueError`` if shorter).
    components : sequence of str, optional
        Basis components to compute; all fifteen if None.
    lead : float, optional
        Time from each trace's first sample to its P arrival (s);
        ``LEAD_SAMPLES / sampling_rate`` if None.

    Returns
    -------
    dict
        ``data`` (source depth, receiver depth, distance, component, time;
        m per N·m or m per N, float64), ``t0`` (s; ``tp - lead`` for each
        trace), ``static``, ``dt`` (s), and the grid: ``source_depths``,
        ``receiver_depths``, ``distances``, ``components``.
    """
    from seis._seis import greens as _greens

    sd = _axis(source_depths, "source_depths")
    rd = _axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    d = _axis(distances, "distances")
    names = list(
        MOMENT_COMPONENTS + FORCE_COMPONENTS if components is None else components
    )
    rate = float(sampling_rate)
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError(f"sampling_rate must be positive and finite, not {rate}")
    dt = 1.0 / rate
    n = None
    if duration is not None:
        dur = float(duration)
        if not (math.isfinite(dur) and dur > 0):
            raise ValueError(f"duration must be positive and finite, not {dur}")
        n = round(dur * rate) + 1
    out = _greens.wholespace(
        float(vp),
        float(vs),
        float(density),
        sd,
        rd,
        d,
        names,
        dt,
        n,
        LEAD_SAMPLES * dt if lead is None else float(lead),
    )
    return {
        **out,
        "dt": dt,
        "source_depths": sd,
        "receiver_depths": rd,
        "distances": d,
        "components": names,
    }


@cite("aki2002")
def compute(
    *,
    vp: float,
    vs: float,
    density: float,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate=None,
    duration=None,
    components=None,
    max_frequency: float | None = None,
    lead: float | None = None,
) -> Store:
    """
    Compute a whole-space Green's-function store.

    Parameters
    ----------
    vp, vs : float
        P and S velocities (m/s); vp must exceed vs·√(4/3).
    density : float
        Density (kg/m³).
    source_depths, distances : array_like of float
        The grid (m), each strictly increasing; distances horizontal.
    receiver_depths : array_like of float, optional
        Receiver depths (m); ``[0.0]`` if None.
    sampling_rate : float, callable or table
        Hz: a number, a function of a distance array, or ``(from_distance,
        rate)`` rows; each run of distances of one rate (and duration)
        forms one block.
    duration : float, callable or table, optional
        Trace length (s), given the same ways; the shortest that reaches
        every static displacement if None.
    components : sequence of str, optional
        Basis components (``ZSS`` ... ``REX``, ``ZVF`` ... ``THF``); all
        fifteen if None.
    max_frequency : float, optional
        Recorded in each block (Hz); a tenth of its sampling rate if None
        (where the triangle-weighted mean of a sample attenuates by 3.2%
        on average).
    lead : float, optional
        Time from each trace's first sample to its P arrival (s);
        ``LEAD_SAMPLES`` samples of the lowest rate if None. Stores to be
        joined by `seis.greens.concat()` need the same lead.

    Returns
    -------
    seis.greens.Store
        One block per sampling rate and duration, its model one row
        (``top`` -inf, Q infinite).

    Raises
    ------
    ValueError
        For an unstable medium, a receiver at a source, a duration too
        short for the static displacement, or bad values.

    Examples
    --------
    ```python
    from seis import greens

    store = greens.wholespace.compute(
        vp=6000.0, vs=3464.0, density=2700.0,
        source_depths=[4000.0, 5000.0], distances=[0.0, 1000.0, 2000.0],
        sampling_rate=100.0,
    )
    ```
    """
    d = _axis(distances, "distances")
    blocks, groups = [], []
    rates = rate_groups(d, sampling_rate, duration)
    # One lead for every block (seismograms align traces on their first
    # samples when they interpolate).
    if lead is None:
        lead = LEAD_SAMPLES / min(rate for _, rate, _ in rates)
    lead = float(lead)
    for idx, rate, dur in rates:
        arrays = compute_arrays(
            vp=vp,
            vs=vs,
            density=density,
            source_depths=source_depths,
            distances=d[idx],
            receiver_depths=receiver_depths,
            sampling_rate=rate,
            duration=dur,
            components=components,
            lead=lead,
        )
        fmax = MAX_FREQUENCY_FRACTION * rate if max_frequency is None else max_frequency
        blocks.append(_block(arrays, fmax, lead))
        groups.append(
            {"distances": d[idx].tolist(), "sampling_rate": rate, "duration": dur}
        )
    model = pd.DataFrame(
        {
            "top": [-math.inf],
            "vp": [float(vp)],
            "vs": [float(vs)],
            "density": [float(density)],
            "qp": [math.inf],
            "qs": [math.inf],
        }
    )
    parameters = {
        "vp": float(vp),
        "vs": float(vs),
        "density": float(density),
        "blocks": groups,
        "max_frequency": max_frequency,
        "lead": lead,
    }
    json.dumps(parameters)
    return Store(
        blocks,
        model=model,
        engine=ENGINE,
        engine_version=ENGINE_VERSION,
        parameters=parameters,
    )


def _block(arrays: dict, max_frequency: float, lead: float):
    return layered_block(
        arrays["data"],
        source_depths=arrays["source_depths"],
        receiver_depths=arrays["receiver_depths"],
        distances=arrays["distances"],
        components=arrays["components"],
        dt=arrays["dt"],
        t0=arrays["t0"],
        static=arrays["static"],
        max_frequency=max_frequency,
        lead=lead,
    )
