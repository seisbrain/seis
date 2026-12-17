"""
Green's functions of a layered, attenuating half-space by the
reflectivity method of QSEIS (Wang, 1999).

`compute()` returns the blocks of basis traces of a store for a model
table and a grid of source depths, receiver depths and distances;
`compute_arrays()` returns the arrays of one sampling. The traces are
the displacement for a step source in m per N·m (moment tensors) or m
per N (forces), Z up, R away from the source, T 90° clockwise from R
seen from above, band-limited by QSEIS's wavelet and zero phase.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from types import MappingProxyType

import numpy as np
import pandas as pd
import xarray as xr

from seis._seis import qseis as _qseis
from seis.core._params import Defaults
from seis.core.traveltime import first_arrival
from seis.core.velocity import layered_model
from seis.greens._engine import rate_groups
from seis.greens._store import MODEL_COLUMNS, Store, layered_block

__all__ = [
    "COMPONENTS",
    "DEFAULTS",
    "LIMITS",
    "MAX_FREQUENCY_TAU",
    "MIN_WAVELET_SAMPLES",
    "compute",
    "compute_arrays",
    "p_times",
]

#: QSEIS's controls and their defaults (see `compute()`).
DEFAULTS = Defaults(_qseis.DEFAULTS)

#: Size limits of one QSEIS run (one source and receiver depth):
#: ``max_samples`` per trace, ``max_spectrum_values`` (frequencies times
#: distances), ``max_bessel_values`` (the Bessel-function table:
#: wavenumbers times distances times 5), ``max_wavenumber_scan`` and
#: ``max_sublayers``.
LIMITS = MappingProxyType(dict(_qseis.LIMITS))

#: ``f·τ`` at which QSEIS's wavelet of duration τ attenuates by 2 %
#: (its spectrum ``sinc(fτ) / (1 - (fτ)²)`` is 0.98): a block's
#: ``max_frequency`` is this over τ.
MAX_FREQUENCY_TAU = float(_qseis.MAX_FREQUENCY_TAU)

#: The shortest wavelet in samples: at 4 its first zero is the Nyquist
#: frequency; shorter ones leave the traces ringing there.
MIN_WAVELET_SAMPLES = float(_qseis.MIN_WAVELET_SAMPLES)

#: The basis components, in the order `compute()` gives them by default.
COMPONENTS = tuple(_qseis.COMPONENTS)

#: The engine name in a store's manifest.
ENGINE = "qseis"

#: The engine version in a store's manifest.
ENGINE_VERSION = "QSEIS 2006a (fomosto-qseis 48f2b6b)"

#: The fewest samples, of a store's lowest rate, from a trace's start to
#: the earliest the wavelet of its P arrival reaches.
LEAD_SAMPLES = 2

_EARTH_RADIUS = 6.371e6

_PARAMS = tuple(DEFAULTS)
# compute() starts every window a lead before P instead.
_STORE_PARAMS = tuple(n for n in DEFAULTS if n not in ("t_start", "t_reduce"))


def _axis(values, name: str) -> np.ndarray:
    """A strictly increasing, non-empty 1-D float64 array."""
    arr = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if arr.ndim != 1 or not len(arr):
        raise ValueError(f"{name} must be a non-empty 1-D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if np.any(np.diff(arr) <= 0):
        raise ValueError(f"{name} must increase strictly")
    return np.ascontiguousarray(arr)


def _model_table(velocity_model) -> pd.DataFrame:
    """
    The model as a table of `MODEL_COLUMNS`: from a DataFrame with those
    columns (``depth`` may stand for ``top``), an `xarray.Dataset` with
    ``vp``, ``vs``, ``density``, ``qp`` and ``qs`` on the dim ``depth``
    (layer tops), or a CSV file of the table.
    """
    if isinstance(velocity_model, str | os.PathLike):
        velocity_model = pd.read_csv(velocity_model)
    if isinstance(velocity_model, xr.Dataset):
        if "depth" not in velocity_model.dims:
            raise ValueError("a model Dataset needs its layers on the dim depth")
        table = velocity_model.to_dataframe().reset_index()
    elif isinstance(velocity_model, pd.DataFrame):
        table = velocity_model
    else:
        raise TypeError(
            "velocity_model must be a DataFrame or xarray.Dataset with columns "
            f"{', '.join(MODEL_COLUMNS)}, or a CSV path, not "
            f"{type(velocity_model).__name__}"
        )
    if "top" not in table.columns and "depth" in table.columns:
        table = table.rename(columns={"depth": "top"})
    missing = [c for c in MODEL_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(
            f"the velocity model lacks {', '.join(missing)}: QSEIS needs "
            f"{', '.join(MODEL_COLUMNS)} (m, m/s, kg/m³, quality factors)"
        )
    return pd.DataFrame(
        {c: table[c].to_numpy(dtype=np.float64, copy=True) for c in MODEL_COLUMNS}
    )


def compute_arrays(
    *,
    depth,
    vp,
    vs,
    density,
    qp,
    qs,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float,
    duration: float | None = None,
    components: Sequence[str] | None = None,
    max_frequency: float | None = None,
    t0=None,
    gradients: bool = False,
    t_start: float | None = None,
    t_reduce: float | None = None,
    sw_algorithm: int | None = None,
    slowness_window: Sequence[float] | None = None,
    wavenumber_sampling: float | None = None,
    aliasing_suppression: float | None = None,
    filter_surface_effects: int | None = None,
    wavelet_duration_samples: float | None = None,
    flat_earth: bool | None = None,
    gradient_resolution: Sequence[float] | None = None,
    legacy_qseis: bool | None = None,
) -> dict:
    """
    Compute the basis traces of a layered model at one sampling.

    Parameters
    ----------
    depth, vp, vs, density, qp, qs : array_like of float
        The model: the top of each layer (m, strictly increasing; the
        first is the free surface, the last layer the half-space), its P
        and S velocities (m/s; vs below 5% of vp is a fluid), density
        (kg/m³) and quality factors (``inf`` for none). With ``gradients``
        the rows are QSEIS's nodes instead: values vary linearly between
        rows at different depths, and two rows at one depth make an
        interface.
    source_depths, distances : array_like of float
        The grid (m), each strictly increasing: depths from the model's
        top, distances horizontal and positive.
    receiver_depths : array_like of float, optional
        Receiver depths (m); ``[0.0]`` (the free surface) if None.
    sampling_rate : float
        Hz.
    duration : float, optional
        Length of every trace (s); if None, long enough for the slowest
        wave of the model to cross the largest source-receiver distance,
        plus a quarter.
    components : sequence of str, optional
        Basis components (`COMPONENTS`); all fifteen if None.
    max_frequency : float, optional
        Hz, as for `compute()`.
    t0 : array_like of float, optional
        The start of each trace (s after the origin time; shape source
        depth, receiver depth, distance), in place of ``t_start`` and
        ``t_reduce``. It must come before the trace's first arrival.
    gradients : bool, default False
        The model rows are QSEIS's nodes (see above), not layers.
    t_start, t_reduce : float, optional
        Start of each trace in s after the origin time at distance zero,
        and the reduction velocity (m/s; 0 for none): a trace at distance
        r starts at ``t_start + r / t_reduce``. In place of ``t0``; the
        start must come before the first arrival.
    sw_algorithm : optional
        As for `compute()`.
    slowness_window : optional
        As for `compute()`.
    wavenumber_sampling : optional
        As for `compute()`.
    aliasing_suppression : optional
        As for `compute()`.
    filter_surface_effects : optional
        As for `compute()`.
    wavelet_duration_samples : optional
        As for `compute()`.
    flat_earth : optional
        As for `compute()`.
    gradient_resolution : optional
        As for `compute()`.
    legacy_qseis : optional
        As for `compute()`.

    Returns
    -------
    dict
        ``data`` (source depth, receiver depth, distance, component, time;
        m per N·m or m per N, float64), ``t0`` (s after the origin time,
        per trace), ``static`` (the last sample of each trace), ``dt``
        (s), ``max_frequency`` (Hz), and the grid: ``source_depths``,
        ``receiver_depths``, ``distances``, ``components``.

    Raises
    ------
    ValueError
        For bad values, a window in which no wave arrives, or a size above
        `LIMITS`.
    """
    params = DEFAULTS.collect(locals(), _PARAMS)
    _qseis.check_params(**params)
    model = [
        np.ascontiguousarray(np.atleast_1d(np.asarray(v, dtype=np.float64)))
        for v in (depth, vp, vs, density, qp, qs)
    ]
    sd = _axis(source_depths, "source_depths")
    rd = _axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    d = _axis(distances, "distances")
    names = list(COMPONENTS if components is None else components)
    if t0 is not None:
        t0 = np.ascontiguousarray(np.asarray(t0, dtype=np.float64))
        if t0.shape != (len(sd), len(rd), len(d)):
            raise ValueError(
                f"t0 must have shape {(len(sd), len(rd), len(d))}, not {t0.shape}"
            )
    rate = float(sampling_rate)
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError(f"sampling_rate must be positive and finite, not {rate}")
    dt = 1.0 / rate
    if max_frequency is not None:
        params["wavelet_duration_samples"] = _wavelet_samples(
            max_frequency, rate, params
        )
    starts = _starts(t0, sd, rd, d, params)
    if duration is None:
        duration = _default_duration(model, sd, rd, d, starts)
    dur = float(duration)
    if not (math.isfinite(dur) and dur > 0):
        raise ValueError(f"duration must be positive and finite, not {dur}")
    samples = dur * rate
    if not samples < LIMITS["max_samples"]:
        raise ValueError(
            f"duration × sampling_rate ({samples:g} samples) is more than the limit "
            f"{LIMITS['max_samples']}"
        )
    n = max(2, round(samples) + 1)
    out = _qseis.compute(
        model, sd, rd, d, names, dt, n, t0=t0, layers=not gradients, **params
    )
    return {
        **out,
        "source_depths": sd,
        "receiver_depths": rd,
        "distances": d,
        "components": names,
    }


def _wavelet_samples(max_frequency, rate: float, params: dict) -> float:
    """The wavelet duration in samples that gives ``max_frequency``."""
    if "wavelet_duration_samples" in params:
        raise ValueError("give max_frequency or wavelet_duration_samples, not both")
    fmax = float(max_frequency)
    highest = MAX_FREQUENCY_TAU * rate / MIN_WAVELET_SAMPLES
    if not (math.isfinite(fmax) and 0 < fmax <= highest):
        raise ValueError(
            f"max_frequency must be positive and at most {highest:.6g} Hz "
            f"({MAX_FREQUENCY_TAU / MIN_WAVELET_SAMPLES:.4f} times the sampling "
            f"rate: a wavelet of {MIN_WAVELET_SAMPLES:g} samples), not {fmax}"
        )
    return MAX_FREQUENCY_TAU * rate / fmax


def _starts(t0, sd, rd, d, params) -> np.ndarray:
    """The start of each trace (source depth, receiver depth, distance)."""
    if t0 is not None:
        return t0
    t_start = float(params.get("t_start", DEFAULTS["t_start"]))
    t_reduce = float(params.get("t_reduce", DEFAULTS["t_reduce"]))
    start = t_start + (d / t_reduce if t_reduce > 0 else 0.0 * d)
    return np.broadcast_to(start, (len(sd), len(rd), len(d)))


def _default_duration(model, sd, rd, d, starts) -> float:
    """Time for the slowest wave of the model to cross each trace's
    source-receiver distance, plus a quarter, less its start: the longest
    over the traces."""
    vp, vs = model[1], model[2]
    slowest = float(np.min(np.where(vs > 0.05 * vp, vs, vp)))
    if not (math.isfinite(slowest) and slowest > 0):
        raise ValueError("vp and vs must be positive")
    dz = np.abs(sd[:, None] - rd[None, :])[:, :, None]
    arrival = 1.25 * np.hypot(d[None, None, :], dz) / slowest
    return float(np.max(arrival - starts))


def p_times(
    velocity_model, *, source_depths, distances, receiver_depths=None, flat_earth=False
) -> np.ndarray:
    """
    The first P arrival of each trace of a grid, the time its window
    starts `compute()`'s ``lead`` before.

    Parameters
    ----------
    velocity_model : pandas.DataFrame, xarray.Dataset or path
        As for `compute()`.
    source_depths, distances, receiver_depths : array_like of float
        The grid (m), as for `compute()`.
    flat_earth : bool, default False
        Trace the rays through the flattened model, as QSEIS computes it.
        Each layer then takes the flattened velocity at its bottom (it
        grows with depth), so the times are early by up to a layer's
        velocity change, never late.

    Returns
    -------
    numpy.ndarray
        Seconds after the origin time: shape (source depth, receiver depth,
        distance).

    Notes
    -----
    Direct and head waves through the layers
    (`seis.core.traveltime.first_arrival()`); a receiver below the
    source takes the reciprocal ray.
    """
    table = _model_table(velocity_model)
    sd = _axis(source_depths, "source_depths")
    rd = _axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    d = _axis(distances, "distances")
    top = table["top"].to_numpy() - table["top"].iloc[0]
    vp = table["vp"].to_numpy()
    if flat_earth:
        bottom = np.append(top[1:], top[-1])
        if np.any(bottom >= 0.5 * _EARTH_RADIUS) or max(sd[-1], rd[-1]) >= (
            0.5 * _EARTH_RADIUS
        ):
            raise ValueError(
                "with flat_earth, depths must be less than half the Earth's radius"
            )

        def flat(z):
            return _EARTH_RADIUS * np.log(_EARTH_RADIUS / (_EARTH_RADIUS - z))

        vp = vp * _EARTH_RADIUS / (_EARTH_RADIUS - bottom)
        top, sd, rd = flat(top), flat(sd), flat(rd)
    # TODO(first-p): use the shared Rust `seis_greens::traveltime::first_p`
    # (head waves above and below, fast lids included) once hspec96's PR
    # #29 lands, so every engine starts its windows from the same arrival.
    # vs is not used for P; layered_model needs it positive.
    model = layered_model(top, vp, 0.5 * vp)
    out = np.empty((len(sd), len(rd), len(d)))
    for i, zs in enumerate(sd.tolist()):
        for j, zr in enumerate(rd.tolist()):
            deep, shallow = max(zs, zr), min(zs, zr)
            for k, r in enumerate(d.tolist()):
                out[i, j, k] = first_arrival(
                    model, deep, r, wave="P", receiver_depth=shallow
                )[0]
    return out


def _block(arrays: dict, lead: float) -> xr.DataArray:
    return layered_block(
        arrays["data"],
        source_depths=arrays["source_depths"],
        receiver_depths=arrays["receiver_depths"],
        distances=arrays["distances"],
        components=arrays["components"],
        dt=arrays["dt"],
        t0=arrays["t0"],
        static=arrays["static"],
        max_frequency=arrays["max_frequency"],
        lead=lead,
    )


def compute(
    velocity_model,
    *,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float | Callable | Sequence[float] | None = None,
    duration: float | Callable | Sequence[float] | None = None,
    components: Sequence[str] | None = None,
    max_frequency: float | None = None,
    lead: float | None = None,
    sw_algorithm: int | None = None,
    slowness_window: Sequence[float] | None = None,
    wavenumber_sampling: float | None = None,
    aliasing_suppression: float | None = None,
    filter_surface_effects: int | None = None,
    wavelet_duration_samples: float | None = None,
    flat_earth: bool | None = None,
    gradient_resolution: Sequence[float] | None = None,
    legacy_qseis: bool | None = None,
) -> Store:
    """
    Compute a Green's-function store of a layered model with QSEIS.

    Parameters
    ----------
    velocity_model : pandas.DataFrame, xarray.Dataset or path
        Layers over a half-space: a table with columns ``top`` (m, the
        first the free surface; ``depth`` is accepted too), ``vp``, ``vs``
        (m/s; vs below 5% of vp is a fluid), ``density`` (kg/m³), ``qp``
        and ``qs`` (``inf`` for no attenuation); a Dataset of those on the
        dim ``depth``; or a CSV file of the table. Density and Q are
        required.
    source_depths, distances : array_like of float
        The grid (m), each strictly increasing: depths from the model's
        top, distances horizontal and positive.
    receiver_depths : array_like of float, optional
        Receiver depths (m); ``[0.0]`` (the free surface) if None.
    sampling_rate : float, callable or table
        Hz: a number, a function of a distance array, or
        ``(from_distance, rate)`` rows; each run of distances of one rate
        (and duration) forms one block.
    duration : float, callable or array_like, optional
        Trace length (s), given the same ways; if None, long enough for
        the slowest wave of the model to cross the largest
        source-receiver distance, plus a quarter. A block's ``static`` is
        its last sample, the final displacement only once every wave has
        passed.
    components : sequence of str, optional
        Basis components (`COMPONENTS`: ``ZSS`` ... ``REX`` for moment
        tensors, ``ZVF`` ... ``THF`` for forces); all fifteen if None.
    max_frequency : float, optional
        Hz: the frequency up to which the traces are valid, the same for
        every block. It sets QSEIS's wavelet (the anti-alias filter, a
        squared half-sine) to the duration τ that attenuates it by 2 %,
        ``τ = MAX_FREQUENCY_TAU / max_frequency``; at most
        `MAX_FREQUENCY_TAU` / `MIN_WAVELET_SAMPLES` (0.044) times a block's
        sampling rate. If None, the wavelet is ``wavelet_duration_samples``
        long and ``max_frequency`` follows from it (by default the
        highest).
    lead : float, optional
        Seconds from each trace's first sample to its first P arrival
        (`p_times()`), the same for every trace of the store. If None,
        half the longest wavelet plus `LEAD_SAMPLES` samples of the lowest
        rate; at least half the longest wavelet, which reaches that far
        before the arrival. Stores to be joined by `seis.greens.concat()`
        need the same lead.
    sw_algorithm : int, optional
        Number of differential transforms (0 to 4) that speed up the
        convergence of the wavenumber integral; 0 suits full wave fields.
    slowness_window : sequence of 4 float, optional
        Slowness cut-offs (s/m) with cosine tapers from the first to the
        second and from the third to the fourth; all zero for the full
        wave field.
    wavenumber_sampling : float, optional
        Wavenumber sampling relative to the spatial Nyquist rate of the
        largest distance (at least 1). The wavenumber sum repeats the
        source at twice this times the largest distance; its static and
        near field reach back. The default, 10, keeps the force traces
        within about 3 % at the largest distance; QSEIS's usual 2.5 errs
        by up to 20 % there. The cost grows in proportion.
    aliasing_suppression : float, optional
        Factor (0 to 1, exclusive) by which waves wrapped around from
        after the window are damped at its start.
    filter_surface_effects : int, optional
        0 with the free surface; 1 without it (the top layer continues
        upward, so a homogeneous model is a whole space); 2 without it but
        with a surface receiver's amplitude corrected.
    wavelet_duration_samples : float, optional
        Duration τ of QSEIS's wavelet in samples (at least
        `MIN_WAVELET_SAMPLES`, 4: a shorter one leaves the traces ringing
        at the Nyquist frequency), in place of
        ``max_frequency``: a block's ``max_frequency`` is then
        ``MAX_FREQUENCY_TAU / τ``.
    flat_earth : bool, optional
        Apply the flat-earth transformation for a spherical Earth.
    gradient_resolution : sequence of 3 float, optional
        For models with gradients (`compute_arrays()`): how finely a
        gradient is cut into homogeneous sublayers, as the change of vp, vs
        and density per sublayer (fractions). A gradient is cut no finer
        than a quarter of the shortest wavelength, so the change can be
        larger in thin gradients.
    legacy_qseis : bool, optional
        Apply QSEIS's wavelet at real frequencies, as the original does,
        for comparisons with it. QSEIS's wavelet is then weighted by the
        undamping of the complex frequencies, so amplitudes are too large
        by up to several percent for long wavelets or strong
        ``aliasing_suppression``. Off by default.

    Returns
    -------
    seis.greens.Store
        One block per sampling rate and duration; each trace starts
        ``lead`` before its P arrival, and its ``static`` is its last
        sample. The samples are point samples of the step response,
        band-limited at ``max_frequency`` by QSEIS's wavelet. The model
        is the table, the parameters the controls given, ``lead``,
        ``max_frequency`` and the blocks' distances and sampling.

    Raises
    ------
    ValueError
        For bad values, a model without density or Q, a window in which no
        wave arrives, or a size above `LIMITS`.

    Notes
    -----
    The parameters left None take `DEFAULTS`. QSEIS computes one
    source and receiver depth at a time, over all distances of a block;
    each runs in parallel over frequencies. `compute_arrays()` takes
    QSEIS's own window start (``t_start``, ``t_reduce``) or one per trace.

    Examples
    --------
    ```python
    import pandas as pd
    from seis import greens

    model = pd.DataFrame({
        "top": [0.0, 2000.0], "vp": [4000.0, 6000.0], "vs": [2300.0, 3500.0],
        "density": [2500.0, 2800.0], "qp": [200.0, 500.0], "qs": [100.0, 250.0],
    })
    store = greens.qseis.compute(
        model, source_depths=[5000.0], distances=[10000.0, 20000.0],
        sampling_rate=10.0, duration=15.0,
    )
    ```
    """
    params = DEFAULTS.collect(locals(), _STORE_PARAMS)
    _qseis.check_params(**params)
    table = _model_table(velocity_model)
    sd = _axis(source_depths, "source_depths")
    rd = _axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    d = _axis(distances, "distances")
    groups = rate_groups(d, sampling_rate, duration)
    lowest = min(rate for _, rate, _ in groups)
    # The longest wavelet of the blocks (s).
    if max_frequency is not None:
        tau = MAX_FREQUENCY_TAU / float(max_frequency)
    else:
        samples = params.get(
            "wavelet_duration_samples", DEFAULTS["wavelet_duration_samples"]
        )
        tau = samples / lowest
    if lead is None:
        lead = 0.5 * tau + LEAD_SAMPLES / lowest
    lead = float(lead)
    if not (math.isfinite(lead) and lead >= 0.5 * tau):
        raise ValueError(
            f"lead must be at least half the longest wavelet, {0.5 * tau:g} s, "
            f"not {lead}"
        )
    tp = p_times(
        table,
        source_depths=sd,
        distances=d,
        receiver_depths=rd,
        flat_earth=bool(params.get("flat_earth", False)),
    )
    model = {c if c != "top" else "depth": table[c].to_numpy() for c in MODEL_COLUMNS}
    blocks, sampling = [], []
    for idx, rate, dur in groups:
        arrays = compute_arrays(
            **model,
            source_depths=sd,
            distances=d[idx],
            receiver_depths=rd,
            sampling_rate=rate,
            duration=dur,
            components=components,
            max_frequency=max_frequency,
            t0=tp[:, :, idx] - lead,
            **params,
        )
        blocks.append(_block(arrays, lead))
        sampling.append(
            {"distances": d[idx].tolist(), "sampling_rate": rate, "duration": dur}
        )
    parameters = {
        # Every control, the defaults included, so the store says how it
        # was made.
        **{
            k: list(v) if isinstance(v, tuple | list) else v
            for k, v in ({n: DEFAULTS[n] for n in _STORE_PARAMS} | params).items()
        },
        "lead": lead,
        "max_frequency": max_frequency,
        "blocks": sampling,
    }
    return Store(
        blocks,
        model=table,
        engine=ENGINE,
        engine_version=ENGINE_VERSION,
        parameters=parameters,
    )
