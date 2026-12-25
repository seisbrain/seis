"""
Layered models: the step-response basis traces of a stack of flat,
homogeneous, attenuating layers over a half-space, by Herrmann's
wavenumber integration (hspec96, Computer Programs in Seismology), as a
`seis.greens.Store`.

The integral over wavenumber is a discrete sum (Bouchon's periodic
sources, spacing ``xleng``) at complex frequencies (damping ``alp`` over
the FFT period), with the asymptotic part of each kernel integrated
analytically; P-SV and SH propagate through compound matrices. Every
trace is band-limited at ``frequency_max`` (flat to it, then a
half-cosine taper to zero at twice it, with the same padding of the
transform as `seis.greens.qseis`), zero phase, and starts and ends by the
same rules as that engine's.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from seis._seis import hspec96 as _hspec96
from seis._seis import qseis as _qseis
from seis.core._params import (
    Defaults,
    check_settings,
    compiled_names,
    takes_settings,
)
from seis.core.velocity import _layer_table
from seis.greens._engine import (
    LEAD_PERIODS,
    MAX_FREQUENCY_FRACTION,
    axis,
    default_duration,
    rate_groups,
)
from seis.greens._store import MODEL_COLUMNS, Store, layered_block

#: The parameters of the binding that are options of `compute()`.
_OPTIONS = ("max_frequency", "lead")

SETTINGS = Defaults({k: v for k, v in _hspec96.DEFAULTS.items() if k not in _OPTIONS})
"""
The ``settings`` of `compute()` and their defaults, by hprep96's own names where
it has one. None is chosen for each run. The function's docstring says what each
one does.
"""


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
    Compute a Green's-function store of a layered model.

    Parameters
    ----------
    velocity_model : pandas.DataFrame or path
        Layers over a half-space, a row each: ``depth`` (that of the top, m,
        positive down), ``vp``, ``vs`` (m/s), ``density``
        (kg/m³), ``qp`` and ``qs`` (``inf`` for no attenuation), the last the
        half-space; or a file of one. No layer may be a fluid.
    source_depths : array_like of float
        Depths (m) below the model's first top, the free surface. A source on
        a layer boundary is in the layer below it.
    distances : array_like of float
        Horizontal distances (m).
    receiver_depths : array_like of float, optional
        Depths (m), as those of the sources; the free surface if None.
    sampling_rate : float, callable or table
        Hz: a number, a function of a distance array, or ``(from_distance,
        rate)`` rows; distances of each rate (and duration) form one block.
    duration : float, callable or table, optional
        How long the traces go on after the first P wave (s), given the same
        ways; if None, 1.25 times as long as the slowest S wave of the model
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
        hspec96's other parameters, only those you change, such as
        ``{"xleng": 200000.0}``:

        - ``xleng``, default None: Distance between the periodic images of the
          source (m). None: so long that their waves arrive after the traces.
        - ``xfac``, default 4: Highest wavenumber, as a multiple of angular
          frequency over the slowest velocity.
        - ``alp``, default 2.5: Damping of what wraps around from after the period
          of the transform, at most 10.
        - ``top_boundary``, default "free": ``"free"`` for the free surface,
          ``"halfspace"`` for none, or ``"rigid"``.
        - ``bottom_boundary``, default "halfspace": The same below the last layer:
          ``"halfspace"``, ``"free"`` or ``"rigid"``.
        - ``causal_q``, default True: Attenuation with the dispersion that goes with
          it; False for velocities that are the same at every frequency.
        - ``reference_frequency``, default 1: Frequency (Hz) at which the model's
          velocities hold. No effect with ``causal_q=False``.
        - ``vred``, default None: Reduction velocity (m/s): traces start ``lead``
          before distance / ``vred``, with ``inf`` before the origin time. That must
          be at least 1 / ``frequency_max`` before the first P wave. None: ``lead``
          before the first P wave.

    Returns
    -------
    seis.greens.Store
        A block for each sampling rate and duration.

    Raises
    ------
    ValueError
        For a model without density or Q or with fluid layers, bad values, or a
        request too large for memory.

    Examples
    --------
    ```python
    import pandas as pd
    from seis import greens

    model = pd.DataFrame({
        "depth": [0.0, 2000.0, 20000.0],
        "vp": [4500.0, 6000.0, 7800.0],
        "vs": [2600.0, 3460.0, 4400.0],
        "density": [2400.0, 2700.0, 3300.0],
        "qp": [200.0, 600.0, 1000.0],
        "qs": [100.0, 300.0, 500.0],
    })
    store = greens.hspec96.compute(
        model, source_depths=[8000.0], distances=[10000.0, 20000.0],
        sampling_rate=10.0, duration=20.0,
    )
    store.index[["distance_min", "distance_max", "frequency_max"]]
    ```

    More in the [guide](../user-guide/hspec96.qmd).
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
    good_to: float | None = None,
) -> Store:
    """`compute()`, or as the original programs do it with ``legacy``. The
    blocks record ``good_to`` as their ``frequency_max`` if given."""
    settings = check_settings(settings, SETTINGS)
    if settings.get("causal_q") is False:
        unused = ["reference_frequency"]
        settings = check_settings(settings, SETTINGS, unused, "causal_q=False")
    options = {"max_frequency": frequency_max, "lead": lead}
    params = settings | {k: v for k, v in options.items() if v is not None}
    _hspec96.check_params(legacy, **params)
    model = _layer_table(velocity_model, MODEL_COLUMNS, program="hspec96")
    layers = [np.ascontiguousarray(model[c].to_numpy()) for c in MODEL_COLUMNS]
    d = axis(distances, "distances")
    sd = axis(source_depths, "source_depths")
    rd = axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    names = list(_hspec96.COMPONENTS if components is None else components)
    rates = rate_groups(d, sampling_rate, duration)
    # one for every block, as seismograms align traces on their first samples
    highest = frequency_max
    if highest is None:
        highest = MAX_FREQUENCY_FRACTION * min(rate for _, rate, _ in rates)
    lead = params.setdefault("lead", LEAD_PERIODS / highest)
    blocks, groups = [], []
    for idx, rate, dur in rates:
        near = d[idx]
        before = lead  # from the first sample to the last first P wave
        if (vred := settings.get("vred")) is not None:
            tp = _qseis.first_p_times(layers, sd, rd, near, layers=True)
            before += float(np.max(tp - near / vred))
        if dur is None:
            total = default_duration(*layers[1:3], sd, rd, near, before, rate)
        else:
            total = before + dur
        n = max(round(total * rate) + 1, 2)
        out = _hspec96.compute(
            *layers, sd, rd, near, 1.0 / rate, n, names, legacy, **params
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
                frequency_max=good_to or out["max_frequency"],
                lead=lead,
            )
        )
        groups.append(
            {
                "distances": near.tolist(),
                "sampling_rate": rate,
                "duration": dur,
                "xleng": out["xleng"],
                "nfft": int(out["nfft"]),
            }
        )
    # (JSON has no number for infinity)
    parameters = {
        k: str(v) if isinstance(v, float) and not math.isfinite(v) else v
        for k, v in {**_hspec96.DEFAULTS, **params, "legacy": legacy}.items()
    }
    parameters["frequency_max"] = parameters.pop("max_frequency")
    return Store(
        blocks,
        velocity_model=model,
        engine="hspec96",
        parameters=parameters | {"blocks": groups},
    )
