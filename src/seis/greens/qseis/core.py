"""
Green's functions of a layered, attenuating half-space by the
reflectivity method of QSEIS (Wang, 1999).

The traces are the displacement for a step source in m per N·m (moment
tensors) or m per N (forces), Z up, R away from the source, T 90° clockwise
from R seen from above: point samples of the zero-phase response, flat to
``frequency_max`` and tapered to zero at twice it by a half-cosine, as
`seis.greens.hspec96` defines it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from seis._seis import qseis as _qseis
from seis.core._params import (
    Defaults,
    check_settings,
    compiled_names,
    takes_settings,
)
from seis.core.velocity import _check_density, _check_metres, _layer_table
from seis.greens._engine import (
    LEAD_PERIODS,
    MAX_FREQUENCY_FRACTION,
    MIN_LEAD_PERIODS,
    axis,
    default_duration,
    rate_groups,
)
from seis.greens._store import MODEL_COLUMNS, Store, layered_block

SETTINGS = Defaults({k: v for k, v in _qseis.DEFAULTS.items() if k != "max_frequency"})
"""
The ``settings`` of `compute()` and their defaults, by the names of QSEIS's
input file. None is chosen for each run. The function's docstring says what each
one does.
"""

#: Those of a gradient, which layers are only when the Earth is flattened.
_GRADIENTS = ("vp_res", "vs_res", "ro_res")


def _axis(values, name: str) -> np.ndarray:
    """`seis.greens._engine.axis()`, whose nodes must increase strictly."""
    arr = axis(values, name)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: must be finite")
    if np.any(np.diff(arr) <= 0):
        raise ValueError(f"{name}: must increase strictly")
    return arr


@compiled_names(max_frequency="frequency_max")
@takes_settings(SETTINGS)
def compute(
    velocity_model,
    *,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float | Callable | Sequence,
    duration: float | Callable | Sequence | None = None,
    components: Sequence[str] | None = None,
    frequency_max: float | None = None,
    lead: float | None = None,
    settings: Mapping | None = None,
) -> Store:
    """
    Compute a Green's-function store of a layered model with QSEIS.

    Parameters
    ----------
    velocity_model : pandas.DataFrame or path
        Layers over a half-space, a row each: ``depth`` (that of the top, m,
        positive down), ``vp``, ``vs`` (m/s; below 5 % of vp the layer is a fluid),
        ``density`` (kg/m³), ``qp`` and ``qs`` (``inf`` for no attenuation), the last
        the half-space; or a CSV file of one.
    source_depths : array_like of float
        Depths (m) below the model's first top, the free surface, strictly
        increasing. A source on a layer boundary is in the layer below it.
    distances : array_like of float
        Horizontal distances (m), above 0 and strictly increasing.
    receiver_depths : array_like of float, optional
        Depths (m), as those of the sources; the free surface if None.
    sampling_rate : float, callable or table
        Hz: a number, a function of a distance array, or ``(from_distance,
        rate)`` rows; distances of each rate (and duration) form one block.
    duration : float, callable or table, optional
        How long the traces go on after the first P wave (s), given the same
        ways; if None, 1.25 times as long as the slowest wave of the model
        takes over the largest source-receiver distance.
    components : sequence of str, optional
        Basis components (``ZSS`` ... ``REX`` for moment tensors, ``ZVF`` ...
        ``THF`` for forces); all fifteen if None.
    frequency_max : float, optional
        The traces are flat up to it (Hz) and tapered to zero at twice it; at
        most a quarter of the sampling rate, the default.
    lead : float, optional
        How long before the first P wave the traces start (s), the same in
        every block; at least 1 / ``frequency_max``, by default four times
        that, as the traces ring before a wave arrives.
    settings : dict, optional
        QSEIS's other parameters by its own names, only those you change, such as
        ``{"isurf": 1}``:

        - ``slw``, default (0.0, 0.0, 0.0, 0.0): Four slownesses (s/m) between which
          waves are kept, with a taper from the first to the second and from the
          third to the fourth. All 0: every wave.
        - ``sample_rate``, default None: Fineness of the wavenumbers, relative to
          the largest distance. None: as fine as the length of the traces needs; a
          number doesn't follow that length, and is fine enough for short traces
          only.
        - ``supp_factor``, default 0.1: What is left of the waves that wrap around
          from after the period of the transform, between 0 and 1.
        - ``isurf``, default 0: 0 with the free surface, 1 without it, 2 without it
          and the amplitude at a receiver on the surface corrected.
        - ``sw_flat_earth_transform``, default False: Flatten a spherical Earth: for
          distant stations.
        - ``vp_res``, default 0.001: Largest step of P velocity (a fraction, QSEIS's
          is in percent) between the thin layers that flattening makes of one.
        - ``vs_res``, default 0.001: The same (a fraction) for the S velocity.
        - ``ro_res``, default 0.001: The same (a fraction) for the density. These
          three need ``sw_flat_earth_transform``.

    Returns
    -------
    seis.greens.Store
        A block for each sampling rate and duration.

    Raises
    ------
    ValueError
        For a model without density or Q, bad values, or a request too large
        for memory.

    Examples
    --------
    ```python
    import pandas as pd
    from seis import greens

    model = pd.DataFrame({
        "depth": [0.0, 2000.0], "vp": [4000.0, 6000.0], "vs": [2300.0, 3500.0],
        "density": [2500.0, 2800.0], "qp": [200.0, 500.0], "qs": [100.0, 250.0],
    })
    store = greens.qseis.compute(
        model, source_depths=[5000.0], distances=[10000.0, 20000.0],
        sampling_rate=10.0, duration=15.0,
    )
    ```

    More in the [guide](../user-guide/qseis.qmd).
    """
    return _compute(False, **locals())


def _compute(
    legacy: bool,
    velocity_model,
    *,
    source_depths,
    distances,
    receiver_depths,
    sampling_rate,
    duration,
    components,
    frequency_max,
    lead,
    settings,
) -> Store:
    """`compute()`, or as the original program does it with ``legacy``."""
    known = Defaults(SETTINGS | _qseis.LEGACY_DEFAULTS) if legacy else SETTINGS
    settings = check_settings(settings, known)
    if not settings.get("sw_flat_earth_transform"):
        given = "layers unless sw_flat_earth_transform is on"
        settings = check_settings(settings, known, _GRADIENTS, given)
    if frequency_max is not None:
        frequency_max = float(frequency_max)
    _qseis.check_params(legacy, max_frequency=frequency_max, **settings)
    if isinstance(velocity_model, str | os.PathLike):
        # (`seis.io` would refuse the layers of water that QSEIS takes)
        velocity_model = pd.read_csv(velocity_model)
    table = _layer_table(velocity_model, MODEL_COLUMNS, program="QSEIS")
    model = [np.ascontiguousarray(table[c].to_numpy()) for c in MODEL_COLUMNS]
    _check_metres(model[1])
    _check_density(model[3])
    sd = _axis(source_depths, "source_depths")
    rd = _axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    d = _axis(distances, "distances")
    names = list(_qseis.COMPONENTS if components is None else components)
    groups = rate_groups(d, sampling_rate, duration)
    lowest = min(rate for _, rate, _ in groups)
    if legacy:
        # QSEIS's wavelet, the longest of the blocks, reaches half its
        # duration before an arrival.
        samples = settings.get("wavelet_duration", _qseis.LEGACY_WAVELET_SAMPLES)
        default = samples / lowest
        shortest, what = 0.5 * default, "half the longest wavelet"
    else:
        # The lowest frequency_max of the blocks.
        fmax = MAX_FREQUENCY_FRACTION * lowest
        if frequency_max is not None:
            fmax = frequency_max
        shortest, default = MIN_LEAD_PERIODS / fmax, LEAD_PERIODS / fmax
        what = f"{MIN_LEAD_PERIODS:g} / frequency_max"
    lead = default if lead is None else float(lead)
    if not (math.isfinite(lead) and lead >= shortest):
        raise ValueError(
            f"lead: must be at least {what}, {shortest:g} s (the band-limited "
            f"response rings before the first arrival), got {lead}"
        )
    params = settings | {"max_frequency": frequency_max}
    # (those the first P wave depends on)
    rays = ("sw_flat_earth_transform", *_GRADIENTS)
    rays = {k: v for k, v in settings.items() if k in rays}
    blocks, sampling = [], []
    for idx, rate, dur in groups:
        near = d[idx]
        if dur is None:
            total = default_duration(*model[1:3], sd, rd, near, lead, rate)
        else:
            total = lead + dur
        samples = total * rate
        if not samples < (most := _qseis.LIMITS["max_samples"]):
            raise ValueError(
                f"(lead + duration) × sampling_rate ({samples:g} samples) is more than "
                f"the limit {most}"
            )
        n = max(2, round(samples) + 1)
        # The first P through the sublayers of the block's runs.
        tp = _qseis.first_p_times(model, sd, rd, near, dt=1.0 / rate, **rays)
        out = _qseis.compute(
            model,
            sd,
            rd,
            near,
            names,
            1.0 / rate,
            n,
            tp - lead,
            legacy=legacy,
            **params,
        )
        blocks.append(
            layered_block(
                out["data"],
                source_depths=sd,
                receiver_depths=rd,
                distances=near,
                components=names,
                dt=out["dt"],
                t0=out["t0"],
                static=out["static"],
                frequency_max=out["max_frequency"],
                lead=lead,
            )
        )
        sampling.append(
            {"distances": near.tolist(), "sampling_rate": rate, "duration": dur}
        )
    # Every control, the defaults included, so the store says how it was made.
    parameters = {
        k: list(v) if isinstance(v, tuple | list) else v
        for k, v in (known | params).items()
    }
    parameters["frequency_max"] = parameters.pop("max_frequency")
    return Store(
        blocks,
        velocity_model=table,
        engine="qseis",
        engine_version="QSEIS 2006a (fomosto-qseis 48f2b6b)",
        parameters=parameters | {"legacy": legacy, "lead": lead, "blocks": sampling},
    )
