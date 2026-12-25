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

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from seis.citations import cite
from seis.core._params import compiled_names
from seis.core.velocity import _check_density, _check_metres
from seis.greens._engine import axis, rate_groups
from seis.greens._store import FORCE_COMPONENTS, MOMENT_COMPONENTS, Store, layered_block

__all__ = ["compute"]

#: Part of a store's manifest: raised when the same inputs give other samples. 2:
#: triangle-weighted means (stores without a version hold interval means).
ENGINE_VERSION = "2"

#: The ``frequency_max`` of a block as a fraction of its sampling rate: the
#: triangle-weighted mean of a sample attenuates it by 3.2% on average.
MAX_FREQUENCY_FRACTION = 0.1

#: Samples (of the store's coarsest rate) from each trace's first sample to
#: its P arrival.
LEAD_SAMPLES = 2


@cite("aki2002")
@compiled_names(vp="velocity_p", vs="velocity_s")
def compute(
    *,
    velocity_p: float,
    velocity_s: float,
    density: float,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float | Callable | Sequence,
    duration: float | Callable | Sequence | None = None,
    components: Sequence[str] | None = None,
    lead: float | None = None,
) -> Store:
    """
    Compute a whole-space Green's-function store.

    Parameters
    ----------
    velocity_p, velocity_s : float
        P and S velocities (m/s); the first must exceed the second times √(4/3).
    density : float
        Density (kg/m³).
    source_depths, distances : array_like of float
        The grid (m), each strictly increasing; distances horizontal.
    receiver_depths : array_like of float, optional
        Receiver depths (m); ``[0.0]`` if None.
    sampling_rate : float, callable or table
        Hz: a number, a function of a distance array, or ``(from_distance,
        rate)`` rows; each run of distances of one rate (and duration)
        forms one block. Samples are means over the sampling interval, so good
        to a tenth of the rate: give a higher one for more.
    duration : float, callable or table, optional
        How long the traces go on after the P wave (s), given the same ways;
        the shortest that reaches every static displacement if None.
    components : sequence of str, optional
        Basis components (``ZSS`` ... ``REX``, ``ZVF`` ... ``THF``); all
        fifteen if None.
    lead : float, optional
        How long before the P wave the traces start (s), the same in every
        block; two samples of the lowest rate if None.

    Returns
    -------
    seis.greens.Store
        One block per sampling rate and duration, its model one row
        (``depth`` -inf, Q infinite).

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
        velocity_p=6000.0, velocity_s=3464.0, density=2700.0,
        source_depths=[4000.0, 5000.0], distances=[0.0, 1000.0, 2000.0],
        sampling_rate=100.0,
    )
    ```

    More in the [guide](../user-guide/greens.qmd#compute-a-store).
    """
    from seis._seis import greens as _greens

    vp, vs, density = float(velocity_p), float(velocity_s), float(density)
    _check_metres(np.array(vp), "velocity_p")
    _check_density(np.array(density))
    d = axis(distances, "distances")
    sd = axis(source_depths, "source_depths")
    rd = axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    names = list(
        MOMENT_COMPONENTS + FORCE_COMPONENTS if components is None else components
    )
    rates = rate_groups(d, sampling_rate, duration)
    # One lead for every block (seismograms align traces on their first
    # samples when they interpolate).
    if lead is None:
        lead = LEAD_SAMPLES / min(rate for _, rate, _ in rates)
    lead = float(lead)
    blocks, groups = [], []
    for idx, rate, dur in rates:
        near, dt = d[idx], 1.0 / rate
        n = None if dur is None else round((lead + dur) * rate) + 1
        out = _greens.wholespace(vp, vs, density, sd, rd, near, names, dt, n, lead)
        blocks.append(
            layered_block(
                out["data"],
                source_depths=sd,
                receiver_depths=rd,
                distances=near,
                components=names,
                dt=dt,
                t0=out["t0"],
                static=out["static"],
                frequency_max=MAX_FREQUENCY_FRACTION * rate,
                lead=lead,
            )
        )
        groups.append(
            {"distances": near.tolist(), "sampling_rate": rate, "duration": dur}
        )
    model = pd.DataFrame(
        {"depth": [-math.inf], "vp": [vp], "vs": [vs], "density": [density]}
        | {"qp": [math.inf], "qs": [math.inf]}
    )
    medium = {"velocity_p": vp, "velocity_s": vs, "density": density}
    return Store(
        blocks,
        velocity_model=model,
        engine="wholespace",
        engine_version=ENGINE_VERSION,
        parameters=medium | {"lead": lead, "blocks": groups},
    )
