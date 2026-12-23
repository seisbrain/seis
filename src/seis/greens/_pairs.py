"""
Stores for given sources and receivers: `compute_for_pairs()` chooses the
grid, the band and the start of the traces that `seis.greens.hspec96` is
asked for. Its docstring says how well each choice below does.
"""

from __future__ import annotations

import itertools
import math
import re

import numpy as np
import pandas as pd

from seis.citations import cite
from seis.core import _warn
from seis.core._checks import each, positive
from seis.core.velocity import _layer_table
from seis.exceptions import GreensStoreError
from seis.greens._store import MODEL_COLUMNS, Store
from seis.warnings import CoarseStoreWarning

#: The largest spacing of the distances, as a fraction of the shortest S
#: wavelength at ``max_frequency``.
DISTANCE_SPACING = 1 / 8

#: Sources less deep than this below the receivers (m) take a fraction smaller
#: in proportion, down to a third: their surface waves are rich in content
#: above ``max_frequency``, some of which a filter keeps.
SHALLOW_DEPTH = 8000.0

#: The largest spacing of distances and depths, as a fraction of the distance
#: between source and receiver: near the source the Green's functions change
#: with the takeoff angle, not over a wavelength.
GEOMETRY_SPACING = 0.1

#: The largest spacing of the depths, as a fraction of the S wavelength at
#: ``max_frequency`` in their layer.
DEPTH_SPACING = 1 / 24

#: How far (m) above an interface the last source depth of the layer over it
#: is: the Green's functions of a moment tensor jump there (the strains do),
#: those of a receiver do not.
JUMP = 1e-3

#: The least band over ``max_frequency`` of a store that hspec96 refuses to
#: compute to a quarter of the sampling rate: a filter rolls off above it.
BAND_FACTOR = 4.0

#: The least periods of that band before the first arrival, from the origin
#: time and from the start of the traces: a band-limited onset is smooth over
#: about one, and what falls before either is lost.
BAND_PERIODS = 2.0


@cite("herrmann2013cps", "bouchon1981", "wang1980")
def compute_for_pairs(
    velocity_model,
    *,
    distances,
    source_depths,
    receiver_depths=None,
    max_frequency: float,
    sampling_rate: float,
    duration: float,
    components=None,
) -> Store:
    """
    Compute a store for given sources and receivers, on a grid it chooses.

    `seis.greens.hspec96.compute()` takes the grid of a store; this takes the
    source-receiver pairs, and asks it for a grid on which
    `seismograms()` interpolates each of them well up to ``max_frequency``.

    Parameters
    ----------
    velocity_model : pandas.DataFrame or path
        A layered model with density and Q, as for
        `seis.greens.hspec96.compute()`.
    distances, source_depths, receiver_depths : float or array_like of float
        The horizontal distance, source depth and receiver depth (m) of each
        pair: arrays of one shape, or of shapes that numpy broadcasts to one,
        such as one depth for all. Depths are below the model's first top;
        receivers are on it if None.
    max_frequency : float
        The highest frequency (Hz) that the seismograms are used to; at most
        a quarter of the sampling rate.
    sampling_rate : float
        Hz.
    duration : float
        Length of the traces (s), which start before the first P arrival.
    components : sequence of str, optional
        Basis components, as for `seis.greens.hspec96.compute()`; all fifteen
        if None. `MOMENT_COMPONENTS` are enough for moment tensors.

    Returns
    -------
    Store
        A store that covers every pair. Its band (``max_frequency`` in its
        index) is a quarter of the sampling rate, or narrower where hspec96
        refuses that.

    Raises
    ------
    ValueError
        For a model without density or Q or with fluid layers, or a bad value.
    GreensStoreError
        If hspec96 refuses the store, mostly for its size: ask for a lower
        ``max_frequency`` or ``sampling_rate`` or a shorter ``duration``, or
        for stores of fewer pairs, and make the seismograms from each.
        (`concat()` joins only stores of one lead, which
        `seis.greens.hspec96.compute()` takes.)

    Warns
    -----
    CoarseStoreWarning
        If the distances had to be further apart than sources shallower than
        8 km ask for.
    WavenumberCapWarning
        As `seis.greens.hspec96.compute()`.

    Notes
    -----
    The store holds frequencies above ``max_frequency`` too, which are
    interpolated less accurately: filter the seismograms to it, above all
    those of sources that are short beside 1/``max_frequency``, for which
    `seismograms()` may give a `CoarseStoreWarning`.

    The store has the pairs' own distances and depths or, where that is fewer
    nodes, a grid:

    - Distances at most an eighth of the shortest S wavelength at
      ``max_frequency`` apart (for sources less than 8 km below the receivers
      less in proportion to their depth, down to a 24th), and a tenth of the
      distance to the shallowest source.
    - Depths at most a 24th of the S wavelength in their layer apart, and a
      tenth of the distance to the nearest receiver (or source), with a source
      depth on either side of each interface.

    Against exact distances from 1 to 60 km (relative L2 of seismograms
    band-passed to 0.02-0.08 Hz), the interpolation is within 1 % out to two
    source depths and, beyond, within 1.1 % for a source at 15 km, 1.4 % at 9
    km, 2.6 % at 6 and 4 km and 3.7 % at 2.5 km. Higher bands do better,
    within 1 % at 0.075-0.3 and 0.25-1 Hz for sources at 2.5 to 15 km. The grid
    of depths adds little: moment tensors inverted from 8 and 30 stations at 22
    to 100 km, with elevations of 0 to 1.2 km, are within 1 % of the truth
    (0.02-0.1 Hz).

    What hspec96 refuses is asked for again, first with distances an eighth of
    the wavelength apart whatever the depth, then with a band of four times
    ``max_frequency``, or of two periods before the first arrival if that is
    more, where this is narrower. That band changes the inverted tensor by at
    most 0.6 % (sources at 2 to 15 km, stations at 2.5 to 30 km).

    Examples
    --------
    ```python
    import pandas as pd
    from seis import greens

    model = pd.DataFrame({
        "top": [0.0, 2000.0, 20000.0],
        "vp": [4500.0, 6000.0, 7800.0],
        "vs": [2600.0, 3460.0, 4400.0],
        "density": [2400.0, 2700.0, 3300.0],
        "qp": [200.0, 600.0, 1000.0],
        "qs": [100.0, 300.0, 500.0],
    })
    store = greens.compute_for_pairs(
        model, distances=[12300.0, 17800.0, 31000.0], source_depths=8000.0,
        max_frequency=0.5, sampling_rate=4.0, duration=40.0,
    )
    store.index[["distance_min", "distance_max", "max_frequency"]]
    ```
    """
    rate = positive("sampling_rate", sampling_rate)
    highest = positive("max_frequency", max_frequency)
    if highest > rate / 4:
        raise ValueError(
            f"max_frequency: must be at most a quarter of the sampling rate ({rate} "
            f"Hz), got {highest}"
        )
    given = {
        "distances": distances,
        "source_depths": source_depths,
        "receiver_depths": 0.0 if receiver_depths is None else receiver_depths,
    }
    pairs = {k: np.asarray(v, dtype=np.float64) for k, v in given.items()}
    for name, values in pairs.items():
        if not values.size:
            raise ValueError(f"{name}: must not be empty")
        good = np.isfinite(values) & (values >= 0)
        each(name, values, good, "must be finite and not negative")
    store, coarse = for_pairs(
        model_table(velocity_model),
        **pairs,
        max_frequency=highest,
        sampling_rate=rate,
        duration=positive("duration", duration),
        components=components,
    )
    if coarse:
        _warn.warn(
            CoarseStoreWarning,
            "hspec96 refuses distances as close as sources shallower than "
            f"{SHALLOW_DEPTH / 1000:g} km ask for: the store is interpolated less "
            "accurately; take a lower max_frequency or stores of fewer pairs",
        )
    return store


def model_table(velocity_model) -> pd.DataFrame:
    """The layers of a 1D model, as `seis.greens.hspec96` takes them."""
    model = _layer_table(velocity_model, MODEL_COLUMNS, program="hspec96")
    if not len(model) or not np.isfinite(model["top"]).all():
        raise ValueError("velocity_model: must have layers, each with a finite top")
    if not (model["vs"] > 0).all():
        raise ValueError(
            "velocity_model: every layer needs a vs above 0: hspec96 has no fluid "
            "layers, such as water"
        )
    return model


def for_pairs(
    model: pd.DataFrame,
    *,
    distances: np.ndarray,
    source_depths: np.ndarray,
    receiver_depths: np.ndarray,
    max_frequency: float,
    sampling_rate: float,
    duration: float,
    components,
) -> tuple[Store, bool]:
    """`compute_for_pairs()` with a `model_table()` and checked arrays, and in
    place of its `CoarseStoreWarning` whether it would give one."""
    from seis.greens import hspec96

    distances, source_depths, receiver_depths = np.broadcast_arrays(
        distances, source_depths, receiver_depths
    )
    vs = model["vs"].to_numpy()
    top = model["top"].to_numpy() - model["top"].iloc[0]
    height = float(abs(source_depths - receiver_depths).min())
    near = float(distances.min())

    def spaced(fraction: float) -> np.ndarray:
        wave = fraction * vs.min() / max_frequency
        return _nodes(
            distances, lambda r: min(wave, GEOMETRY_SPACING * math.hypot(r, height))
        )

    def depths(own: np.ndarray, others: np.ndarray, jump: float) -> np.ndarray:
        def step(z):
            wave = DEPTH_SPACING * vs[top <= z][-1] / max_frequency
            return min(wave, GEOMETRY_SPACING * math.hypot(near, abs(others - z).min()))

        return _nodes(own, step, top, jump)

    grids = [spaced(DISTANCE_SPACING * min(max(height / SHALLOW_DEPTH, 1 / 3), 1.0))]
    wide = spaced(DISTANCE_SPACING)
    if len(wide) < len(grids[0]):
        grids.append(wide)
    full = sampling_rate / 4
    # (by default hspec96 starts a twentieth of the duration before P)
    bands: list[tuple[float, float | None]] = [(full, None)]
    # no later than the first arrival, which no ray is ahead of
    first = math.hypot(near, height) / model["vp"].max()
    if first * full > BAND_PERIODS and BAND_FACTOR * max_frequency < full:
        band = max(BAND_FACTOR * max_frequency, BAND_PERIODS / first)
        bands.append((band, max(BAND_PERIODS / band, duration / 20)))
    sources = depths(source_depths, receiver_depths, JUMP)
    receivers = depths(receiver_depths, source_depths, 0.0)
    refusals: list[tuple[str, ValueError]] = []
    for (band, lead), grid in itertools.product(bands, grids):
        try:
            store = hspec96.compute(
                model,
                source_depths=sources,
                distances=grid,
                receiver_depths=receivers,
                sampling_rate=sampling_rate,
                duration=duration,
                components=components,
                max_frequency=band,
                lead=lead,
            )
        except ValueError as e:
            # without hspec96's advice, on parameters that are chosen here
            why = re.split(r": lower |: split |, split ", str(e))[0]
            refusals.append((f"to {band:g} Hz at {len(grid)} distances, {why}", e))
            continue
        return store, grid is wide
    raise GreensStoreError(
        f"hspec96 refuses a store of {len(sources)} source and {len(receivers)} "
        f"receiver depths: {'; '.join(why for why, _ in refusals)}"
    ) from refusals[0][1]


def _nodes(values, step, tops=(), jump: float = 0.0) -> np.ndarray:
    """The distinct ``values`` or, where those are fewer, nodes from the least
    to the greatest, each at most ``step(x)`` after the one at ``x``, with one
    at each of ``tops`` between them and one ``jump`` above it."""
    exact = np.unique(values)
    lo, hi = float(exact[0]), float(exact[-1])
    starts = [lo, *(float(t) for t in tops if lo < t <= hi)]
    ends = [*(t - jump for t in starts[1:]), hi]
    nodes: list[float] = []
    for start, end in zip(starts, ends, strict=True):
        nodes.append(start)
        while nodes[-1] < end and len(nodes) < len(exact):
            nodes.append(nodes[-1] + step(nodes[-1]))
        nodes[-1] = max(start, end)
    return np.unique(nodes) if len(nodes) < len(exact) else exact
