"""
Stores for given sources and receivers: `compute_for_pairs()` chooses the
grid and the band that `seis.synthetic.hspec96` is asked for. How well each choice
below does is on the page "About Green's-function stores".
"""

from __future__ import annotations

import math

import numpy as np

from seis.citations import cite
from seis.core._checks import each, positive
from seis.core._params import compiled_names
from seis.core.earth import LayeredModel, ModelLike, model_for
from seis.exceptions import GreensStoreError
from seis.synthetic._engine import LEAD_PERIODS
from seis.synthetic._store import Store
from seis.synthetic._synth import NODE_SPACING

#: Sources less deep than this below the receivers (m) take a `NODE_SPACING`
#: smaller in proportion, down to a third: their surface waves are rich in content
#: above ``frequency_max``, some of which a filter keeps.
SHALLOW_DEPTH = 8000.0

#: The largest spacing of distances and depths, as a fraction of the distance
#: between source and receiver: near the source the Green's functions change
#: with the takeoff angle, not over a wavelength.
GEOMETRY_SPACING = 0.1

#: The largest spacing of the depths, as a fraction of the S wavelength at
#: ``frequency_max`` in their layer (and at most a `NODE_SPACING`).
DEPTH_SPACING = 1 / 24

#: How far (m) above an interface the last source depth of the layer over it
#: is: the Green's functions of a moment tensor jump there (the strains do),
#: those of a receiver do not.
JUMP = 1e-3

#: The band of a store over ``frequency_max``: a filter rolls off above it.
BAND_FACTOR = 4.0

#: The least periods of that band from the origin time to the first arrival:
#: a band-limited onset is smooth over about one, and what falls before the
#: origin time is lost.
BAND_PERIODS = 2.0


@cite("herrmann2013cps", "bouchon1981", "wang1980")
def compute_for_pairs(
    velocity_model: ModelLike,
    *,
    distances,
    source_depths,
    receiver_depths=None,
    frequency_max: float,
    sampling_rate: float,
    duration: float,
    components=None,
) -> Store:
    """
    Compute a store for given sources and receivers, on a grid it chooses.

    `seis.synthetic.hspec96.compute()` takes the grid of a store; this takes the
    source-receiver pairs, and asks it for a grid on which `seismograms()`
    interpolates each of them well up to ``frequency_max``.

    Parameters
    ----------
    velocity_model : LayeredModel, pandas.DataFrame or path
        The [earth model](../user-guide/earth_models.qmd): layers with ``vs``,
        ``density``, ``qp`` and ``qs``, none of them a fluid.
    distances, source_depths, receiver_depths : float or array_like of float
        The horizontal distance, source depth and receiver depth (m) of each
        pair: arrays of one shape, or of shapes that numpy broadcasts to one,
        such as one depth for all. Depths are below the model's first top;
        receivers are on it if None. A source on a layer boundary is in the
        layer below it.
    frequency_max : float
        The highest frequency (Hz) you use the seismograms to; at most a
        quarter of the sampling rate. They hold higher ones too, less
        exactly: filter those out.
    sampling_rate : float
        Hz.
    duration : float
        How long the traces go on after the first P wave (s).
    components : sequence of str, optional
        Basis components, as for `seis.synthetic.hspec96.compute()`; all fifteen
        if None. `MOMENT_COMPONENTS` are enough for moment tensors.

    Returns
    -------
    Store
        A store that covers every pair, for `seismograms()`.

    Raises
    ------
    ValueError
        For a model without density or Q or with fluid layers, or a bad value.
    GreensStoreError
        If hspec96 refuses the store, mostly for its size: ask for a lower
        ``frequency_max`` or ``sampling_rate`` or a shorter ``duration``, or
        for stores of fewer pairs, and make the seismograms from each.

    Examples
    --------
    ```python
    import seis
    from seis import synthetic

    model = seis.LayeredModel(
        depth_min=[0, 2000, 20000], vp=[4500, 6000, 7800], vs=[2600, 3460, 4400],
        density=[2400, 2700, 3300], qp=[200, 600, 1000], qs=[100, 300, 500],
    )
    store = synthetic.compute_for_pairs(
        model, distances=[12300.0, 17800.0, 31000.0], source_depths=8000.0,
        frequency_max=0.5, sampling_rate=4.0, duration=40.0,
    )
    store.index[["distance_min", "distance_max", "frequency_max"]]
    ```

    More in the [guide](../user-guide/hspec96.qmd#compute-a-store-for-your-stations).
    """
    rate = positive("sampling_rate", sampling_rate)
    highest = positive("frequency_max", frequency_max)
    if highest > rate / 4:
        raise ValueError(
            f"frequency_max: must be at most a quarter of the sampling rate ({rate} "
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
    return for_pairs(
        model_for("hspec96", velocity_model),
        **pairs,
        frequency_max=highest,
        sampling_rate=rate,
        duration=positive("duration", duration),
        components=components,
    )


@compiled_names(max_frequency="frequency_max")
def for_pairs(
    model: LayeredModel,
    *,
    distances: np.ndarray,
    source_depths: np.ndarray,
    receiver_depths: np.ndarray,
    frequency_max: float,
    sampling_rate: float,
    duration: float,
    components,
) -> Store:
    """`compute_for_pairs()` with a model that hspec96 can take and checked arrays."""
    from seis.synthetic.hspec96.core import _compute

    distances, source_depths, receiver_depths = np.broadcast_arrays(
        distances, source_depths, receiver_depths
    )
    vs, top = model._values("vs"), model._values("depth_min")
    top = top - top[0]
    height = float(abs(source_depths - receiver_depths).min())
    near = float(distances.min())

    shallow = min(max(height / SHALLOW_DEPTH, 1 / 3), 1.0)
    wave = shallow * NODE_SPACING * vs.min() / frequency_max
    grid = _nodes(
        distances, lambda r: min(wave, GEOMETRY_SPACING * math.hypot(r, height))
    )

    def depths(own: np.ndarray, others: np.ndarray, jump: float) -> np.ndarray:
        def step(z):
            wave = min(DEPTH_SPACING * vs[top <= z][-1], NODE_SPACING * vs.min())
            across = GEOMETRY_SPACING * math.hypot(near, abs(others - z).min())
            return min(wave / frequency_max, across)

        return _nodes(own, step, top, jump)

    sources = depths(source_depths, receiver_depths, JUMP)
    receivers = depths(receiver_depths, source_depths, 0.0)
    # no later than the first arrival, which no ray is ahead of
    first = math.hypot(near, height) / model._values("vp").max()
    least = BAND_PERIODS / first if first else math.inf
    usual = min(BAND_FACTOR * frequency_max, sampling_rate / 4)
    band = min(max(usual, least), sampling_rate / 4)
    try:
        return _compute(
            False,
            model,
            source_depths=sources,
            distances=grid,
            receiver_depths=receivers,
            sampling_rate=sampling_rate,
            duration=duration,
            components=components,
            frequency_max=band,
            # that of the usual band, so that stores of other pairs can be joined
            lead=LEAD_PERIODS / usual,
            settings=None,
            good_to=frequency_max,
        )
    except ValueError as e:
        raise GreensStoreError(
            f"hspec96 refuses a store of {len(grid)} distances, {len(sources)} source "
            f"and {len(receivers)} receiver depths to {band:g} Hz: {e}"
        ) from e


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
