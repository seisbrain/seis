"""
Layered models: the step-response basis traces of a stack of flat,
homogeneous, attenuating layers over a half-space, by Herrmann's
wavenumber integration (hspec96, Computer Programs in Seismology), as a
`seis.greens.Store`.

The integral over wavenumber is a discrete sum (Bouchon's periodic
sources, spacing ``xleng``) at complex frequencies (damping ``alp`` over
the FFT period), with the asymptotic part of each kernel integrated
analytically; P-SV and SH propagate through compound matrices. Every
trace is band-limited at ``max_frequency`` (flat to it, then a
half-cosine taper to zero at twice it, with the same padding of the
transform as `seis.greens.qseis`), zero phase, and starts at ``t0``
before the first P arrival.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import xarray as xr

from seis._seis import hspec96 as _hspec96
from seis.citations import cite
from seis.core import warnings as aw
from seis.core._params import Defaults
from seis.greens._engine import rate_groups
from seis.greens._store import MODEL_COLUMNS, Store, layered_block
from seis.greens._warnings import WavenumberCapWarning

__all__ = ["DEFAULTS", "ENGINE", "LEAD_FRACTION", "compute", "compute_arrays"]

#: The engine name in a store's manifest.
ENGINE = "hspec96"

DEFAULTS = Defaults(_hspec96.DEFAULTS)
"""
Default values of the keyword parameters left ``None``, from the Rust
binding (read-only; ``dict(DEFAULTS)`` is a mutable copy). A default of
``None`` is chosen per call, as `compute()` describes.
"""

#: The default duration as a multiple of the time an S wave at 90 % of the
#: slowest S velocity takes to the farthest receiver.
DURATION_FACTOR = 1.25

#: The default lead of every trace before its first P arrival, as a fraction
#: of the longest trace of a store: a band-limited trace rings before its
#: arrivals.
LEAD_FRACTION = 0.05

_NAMES = tuple(DEFAULTS)


def _axis(values, name: str) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if arr.ndim != 1 or not len(arr):
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    return np.ascontiguousarray(arr)


def _model(velocity_model) -> pd.DataFrame:
    """The model as a table of `MODEL_COLUMNS`: a DataFrame (``top`` or
    ``depth``), a 1D Dataset on ``depth`` or a path."""
    from seis import io as sio

    model = sio.as_velocity_model(
        velocity_model, program="hspec96", only_1d="give a layered model"
    )
    if isinstance(model, xr.Dataset):
        if set(model.dims) != {"depth"}:
            raise ValueError(
                "hspec96 supports 1D velocity models only (a Dataset on depth); "
                "give a layered model"
            )
        model = model.to_dataframe().reset_index()
    if not isinstance(model, pd.DataFrame):
        raise TypeError(
            "velocity_model must be a DataFrame, an xarray Dataset or a path, "
            f"not {type(model).__name__}"
        )
    if "top" not in model.columns and "depth" in model.columns:
        model = model.rename(columns={"depth": "top"})
    missing = [c for c in MODEL_COLUMNS if c not in model.columns]
    if missing:
        raise ValueError(
            f"hspec96 needs the model columns {', '.join(MODEL_COLUMNS)}; it has no "
            f"{', '.join(missing)} (density in kg/m³; qp and qs the quality factors, "
            "inf for no attenuation)"
        )
    return pd.DataFrame(
        {c: model[c].to_numpy(dtype=np.float64, copy=True) for c in MODEL_COLUMNS}
    )


def _json_value(value):
    """``value`` for the manifest's JSON: non-finite floats as text."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _default_duration(model: pd.DataFrame, sd, rd, distances) -> float:
    """`DURATION_FACTOR` times the travel time at 90 % of the slowest S
    velocity over the longest source-receiver distance."""
    dz = max(np.max(sd) - np.min(rd), np.max(rd) - np.min(sd), 0.0)
    r = math.hypot(float(np.max(distances)), float(dz))
    vs = float(model["vs"].min())
    if not vs > 0:
        raise ValueError("the model's vs must be positive")
    return DURATION_FACTOR * r / (0.9 * vs)


_CITE = ("herrmann2013cps", "bouchon1981", "wang1980")


@cite(*_CITE)
def compute_arrays(
    velocity_model,
    *,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float,
    duration: float | None = None,
    components=None,
    alp: float | None = None,
    xleng: float | None = None,
    xfac: float | None = None,
    max_frequency: float | None = None,
    causal_q: bool | None = None,
    reference_frequency: float | None = None,
    top_boundary: str | None = None,
    bottom_boundary: str | None = None,
    lead: float | None = None,
    reduction_velocity: float | None = None,
    legacy_hspec96: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    """
    Compute the basis traces of a layered model at one sampling rate.

    Parameters
    ----------
    velocity_model : pandas.DataFrame, xarray.Dataset or path
        As for `compute()`.
    source_depths, distances, receiver_depths : array_like of float
        As for `compute()`; float64 arrays are read without a copy.
    sampling_rate : float
        Hz.
    duration : float, optional
        Trace length (s); as for `compute()` if None.
    components : sequence of str, optional
        As for `compute()`.
    alp, xleng, xfac, max_frequency, reference_frequency : float, optional
        As for `compute()`.
    causal_q, legacy_hspec96 : bool, optional
        As for `compute()`.
    top_boundary, bottom_boundary : str, optional
        As for `compute()`.
    lead : float, optional
        As for `compute()`; `LEAD_FRACTION` of the trace length if None.
    reduction_velocity : float, optional
        As for `compute()`.

    Returns
    -------
    dict
        ``data`` (source depth, receiver depth, distance, component, time;
        m per N·m or m per N, float64), ``t0`` (s after the origin, per
        source depth, receiver depth and distance), ``static`` (the
        displacement after the window, as ``data`` without time),
        ``cap_limited`` (bool per source and receiver depth: a
        `WavenumberCapWarning` names those that are true), ``dt``
        (s), ``lead`` (s), ``max_frequency`` (Hz, the top of the flat
        band),
        ``xleng`` (m, the one used), ``nfft`` and ``alpha`` (the damping,
        1/s), and the grid: ``source_depths``, ``receiver_depths``,
        ``distances`` and ``components``; ``model``, the model table.

    Raises
    ------
    ValueError
        For a model without density or Q, fluid layers, bad values or a
        request too large for memory.

    Warns
    -----
    WavenumberCapWarning
        For source and receiver depths whose static displacement the
        low-frequency wavenumber cap leaves inaccurate (one depth under a
        free surface, or near it with one of them on it).
    """
    params = DEFAULTS.collect(locals(), _NAMES)
    out = _arrays(
        _model(velocity_model),
        source_depths=_axis(source_depths, "source_depths"),
        receiver_depths=_axis(
            [0.0] if receiver_depths is None else receiver_depths, "receiver_depths"
        ),
        distances=_axis(distances, "distances"),
        sampling_rate=sampling_rate,
        duration=duration,
        components=components,
        params=params,
        _debug_input_addresses=_debug_input_addresses,
    )
    _warn_capped(_capped_pairs(out))
    return out


def _arrays(
    model: pd.DataFrame,
    *,
    source_depths: np.ndarray,
    receiver_depths: np.ndarray,
    distances: np.ndarray,
    sampling_rate,
    duration,
    components,
    params: dict,
    _debug_input_addresses: bool = False,
) -> dict:
    """`compute_arrays()` on checked axes and collected keywords, without
    its warning."""
    sd, rd, d = source_depths, receiver_depths, distances
    names = list(_hspec96.COMPONENTS if components is None else components)
    rate = float(sampling_rate)
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError(f"sampling_rate must be positive and finite, not {rate}")
    dt = 1.0 / rate
    if duration is None:
        duration = _default_duration(model, sd, rd, d)
    dur = float(duration)
    if not (math.isfinite(dur) and dur > 0):
        raise ValueError(f"duration must be positive and finite, not {dur}")
    n = max(round(dur * rate) + 1, 2)
    if params.get("lead") is None:
        params = {**params, "lead": LEAD_FRACTION * (n - 1) * dt}
    out = _hspec96.compute(
        *(model[c].to_numpy() for c in MODEL_COLUMNS),
        sd,
        rd,
        d,
        dt,
        n,
        names,
        _debug_input_addresses=_debug_input_addresses,
        **params,
    )
    return {
        **out,
        "lead": float(params["lead"]),
        "source_depths": sd,
        "receiver_depths": rd,
        "distances": d,
        "components": names,
        "model": model,
    }


def _capped_pairs(out: dict) -> list[str]:
    """The depth pairs (source/receiver, m) whose sum the cap limits."""
    sd, rd = out["source_depths"], out["receiver_depths"]
    return [f"{sd[i]:g}/{rd[j]:g}" for i, j in np.argwhere(out["cap_limited"])]


def _warn_capped(pairs: list[str]) -> None:
    aw.warn_events(
        WavenumberCapWarning,
        "end hspec96's wavenumber sum, capped at low frequency, short of what "
        "their static displacement needs: their static and late displacement "
        "may be far off (a larger alp, a higher max_frequency or a shorter "
        "duration raises the cap)",
        pairs,
        noun="depth pair(s) (source/receiver, m)",
    )


@cite(*_CITE)
def compute(
    velocity_model,
    *,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate=None,
    duration=None,
    components=None,
    alp: float | None = None,
    xleng: float | None = None,
    xfac: float | None = None,
    max_frequency: float | None = None,
    causal_q: bool | None = None,
    reference_frequency: float | None = None,
    top_boundary: str | None = None,
    bottom_boundary: str | None = None,
    lead: float | None = None,
    reduction_velocity: float | None = None,
    legacy_hspec96: bool | None = None,
) -> Store:
    r"""
    Compute a Green's-function store of a layered model.

    Parameters
    ----------
    velocity_model : pandas.DataFrame, xarray.Dataset or path
        Layers over a half-space: ``top`` (m, positive down, strictly
        increasing; ``depth`` is accepted too), ``vp``, ``vs`` (m/s),
        ``density`` (kg/m³), ``qp`` and ``qs`` (quality factors, ``inf``
        for none), one row per layer, the last the half-space. Missing
        density or Q raises; fluid layers (vs = 0) are not supported.
    source_depths, distances : array_like of float
        The grid (m): depths below the model's first top (the free
        surface; positive down), and horizontal distances.
    receiver_depths : array_like of float, optional
        Receiver depths (m), as the source depths; the free surface if
        None.
    sampling_rate : float, callable or table
        Hz: a number, a function of a distance array, or ``(from_distance,
        rate)`` rows; distances of each rate (and duration) form one block.
    duration : float, callable or table, optional
        Trace length (s), given the same ways; if None, `DURATION_FACTOR`
        times the time an S wave at 90 % of the slowest S velocity takes
        over the longest source-receiver distance of each block.
    components : sequence of str, optional
        Basis components (``ZSS`` ... ``REX``, ``ZVF`` ... ``THF``); all
        fifteen if None.
    alp : float, default 2.5
        The damping of the complex frequency, $\omega - i\,\mathrm{alp}/T$
        with $T$ the FFT period (hprep96 ``-ALP``); at most 10.
    xleng : float, optional
        Bouchon's source spacing $L$ (m), the wavenumber step being
        $2\pi/L$; if None, long enough that no periodic image of the
        source arrives until enough FFT periods after the last sample to
        damp it by 1e-3 (three at the default ``alp``, ten at ln 2).
    xfac : float, default 4.0
        The highest wavenumber at high frequency, as a multiple of
        $\omega/v_\mathrm{min}$ (hprep96 ``-XF``).
    max_frequency : float, optional
        The top of the flat band (Hz), at most half the Nyquist frequency
        (the default): a half-cosine taper takes the response to zero
        between it and twice it. The traces are point samples of this
        band-limited, zero-phase response, and each block records it as
        given. The FFT is padded as `seis.greens.qseis` pads it: to at
        least 128 periods of it (up to 65,536 samples), long enough that
        undoing the damping at the end of the latest trace amplifies by at
        most 10 (or ``exp(alp)``, up to 20), and long enough to reach
        each trace's settling time, three times the slowest S wave's
        travel time over the source-receiver distance; and by four periods
        more on either side of the static sample, read at the later of the
        settling time and halfway to the period's end (but at least four
        periods before the period's end).
    causal_q : bool, default True
        Futterman's causal attenuation; False for the non-causal operator.
    reference_frequency : float, default 1.0
        The frequency (Hz) at which the velocities apply with causal Q.
    top_boundary, bottom_boundary : str, default "free", "halfspace"
        The boundary conditions: ``"free"``, ``"halfspace"`` (the adjacent
        layer continues) or ``"rigid"``.
    lead : float, optional
        The time (s, at least 0) from the first sample of each trace to its
        first P arrival, or to distance / ``reduction_velocity`` when that
        is set: a band-limited trace rings before its arrivals. One for
        every block (stores join only with equal leads); if None,
        `LEAD_FRACTION` of the longest trace, added to the default
        durations. A trace may not start after its first P arrival.
    reduction_velocity : float, optional
        m/s; ``inf`` starts every trace ``lead`` before the origin time.
    legacy_hspec96 : bool, default False
        Reproduce hprep96, hspec96 and hpulse96 where seis departs from
        them: no padding of the FFT, no taper (the band is cut at
        ``max_frequency`` on the FFT grid), no correction of the static
        offset aliased from the following windows, hprep96's ``xleng``,
        hspec96's wavenumber limits.

    Returns
    -------
    seis.greens.Store
        One block per sampling rate and duration; the manifest records the
        parameters and, per block, the ``xleng`` used.

    Raises
    ------
    ValueError
        For a model without density or Q, fluid layers, bad values or a
        request too large for memory.

    Warns
    -----
    WavenumberCapWarning
        For source and receiver depths whose static displacement the
        low-frequency wavenumber cap leaves inaccurate (one depth under a
        free surface, or near it with one of them on it).

    Examples
    --------
    ```python
    import numpy as np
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
    store = greens.hspec96.compute(
        model, source_depths=[8000.0], distances=[10000.0, 20000.0],
        sampling_rate=10.0, duration=20.0,
    )
    store.index[["distance_min", "distance_max", "max_frequency"]]
    ```
    """
    params = DEFAULTS.collect(locals(), _NAMES)
    model = _model(velocity_model)
    d = _axis(distances, "distances")
    sd = _axis(source_depths, "source_depths")
    rd = _axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    if sampling_rate is None:
        raise ValueError("sampling_rate is required")
    rates = rate_groups(d.tolist(), sampling_rate, duration)
    durations = [
        _default_duration(model, sd, rd, d[idx]) if given is None else given
        for idx, _, given in rates
    ]
    if lead is None:
        # one lead for every block (seismograms align traces on their first
        # samples), which default durations add to their length
        params["lead"] = LEAD_FRACTION * max(durations)
    blocks, groups, capped = [], [], []
    for (idx, rate, given), dur in zip(rates, durations, strict=True):
        dur = dur + params["lead"] if given is None else dur
        arrays = _arrays(
            model,
            source_depths=sd,
            distances=d[idx],
            receiver_depths=rd,
            sampling_rate=rate,
            duration=dur,
            components=components,
            params=params,
        )
        capped += _capped_pairs(arrays)
        blocks.append(
            layered_block(
                arrays["data"],
                source_depths=arrays["source_depths"],
                receiver_depths=arrays["receiver_depths"],
                distances=arrays["distances"],
                components=arrays["components"],
                dt=arrays["dt"],
                t0=arrays["t0"],
                static=arrays["static"],
                max_frequency=arrays["max_frequency"],
                lead=arrays["lead"],
            )
        )
        groups.append(
            {
                "distances": d[idx].tolist(),
                "sampling_rate": rate,
                "duration": dur,
                "xleng": arrays["xleng"],
                "nfft": int(arrays["nfft"]),
            }
        )
    parameters = {k: _json_value(v) for k, v in {**DEFAULTS, **params}.items()} | {
        "blocks": groups
    }
    _warn_capped(capped)
    return Store(blocks, model=model, engine=ENGINE, parameters=parameters)
