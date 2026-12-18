"""
Green's functions of a layered, attenuating half-space by the
reflectivity method of QSEIS (Wang, 1999).

`compute()` returns the blocks of basis traces of a store for a model
table and a grid of source depths, receiver depths and distances;
`compute_arrays()` returns the arrays of one sampling. The traces are
the displacement for a step source in m per N·m (moment tensors) or m
per N (forces), Z up, R away from the source, T 90° clockwise from R
seen from above: point samples of the zero-phase response, flat to
``max_frequency`` and tapered to zero at twice it by a half-cosine, as
`seis.greens.hspec96` defines it.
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
from seis.greens._engine import rate_groups
from seis.greens._store import MODEL_COLUMNS, Store, layered_block

__all__ = [
    "COMPONENTS",
    "DEFAULTS",
    "LEAD_PERIODS",
    "LIMITS",
    "MAX_FREQUENCY_FRACTION",
    "MAX_FREQUENCY_TAU",
    "MIN_LEAD_PERIODS",
    "compute",
    "compute_arrays",
    "p_times",
]

DEFAULTS = Defaults(_qseis.DEFAULTS)
"""
QSEIS's controls and their defaults (see `compute()`), from the Rust
binding (read-only; ``dict(DEFAULTS)`` is a mutable copy). A default of
``None`` is chosen per call: ``max_frequency`` from the sampling rate,
``wavelet_duration_samples`` (with ``legacy_qseis``) 4 samples.
"""

#: Size limits of one QSEIS run (one source and receiver depth):
#: ``max_samples`` per trace, ``max_spectrum_values`` (frequencies times
#: distances), ``max_bessel_values`` (the Bessel-function table:
#: wavenumbers times distances times 5), ``max_wavenumber_scan``,
#: ``max_wavenumbers`` (per frequency), ``max_work`` (frequencies times
#: wavenumbers times sublayers and distances, some hours on one core),
#: ``max_sublayers`` and ``max_output_values``.
LIMITS = MappingProxyType(dict(_qseis.LIMITS))

#: ``f·τ`` at which QSEIS's wavelet of duration τ attenuates by 2 %
#: (its spectrum ``sinc(fτ) / (1 - (fτ)²)`` is 0.98): with
#: ``legacy_qseis``, a block's ``max_frequency`` is this over τ.
MAX_FREQUENCY_TAU = float(_qseis.MAX_FREQUENCY_TAU)

#: The highest ``max_frequency``, and its default, as a fraction of a
#: block's sampling rate: half the Nyquist frequency, where the taper above
#: it reaches the Nyquist frequency.
MAX_FREQUENCY_FRACTION = float(_qseis.MAX_FREQUENCY_FRACTION)

#: The shortest time from a trace's first sample to its first P arrival, in
#: periods of ``max_frequency``: the band-limited response rings before
#: the arrival, and the traces lose what rings more than a sample before
#: their first sample. A step loses at most 1 % of itself from one period
#: on (0.1 % from one and a half); whole-space traces lost up to 1.8 % of
#: their peak at one period.
MIN_LEAD_PERIODS = float(_qseis.MIN_LEAD_PERIODS)

#: `compute()`'s default lead, in periods of the lowest ``max_frequency``
#: of a store: a step then loses 0.01 % of itself, whole-space traces
#: lost under 0.1 % of their peak, and an explosion's static displacement
#: kilometres away, far below the peak, under 1 % of itself (7 % at two
#: periods).
LEAD_PERIODS = 4.0

#: The basis components, in the order `compute()` gives them by default.
COMPONENTS = tuple(_qseis.COMPONENTS)

#: The engine name in a store's manifest.
ENGINE = "qseis"

#: The engine version in a store's manifest.
ENGINE_VERSION = "QSEIS 2006a (fomosto-qseis 48f2b6b)"

_PARAMS = tuple(DEFAULTS)
# compute() starts every window a lead before P instead, and records
# max_frequency itself.
_STORE_PARAMS = tuple(
    n for n in DEFAULTS if n not in ("t_start", "t_reduce", "max_frequency")
)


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
        Hz, as for `compute()`; half the Nyquist frequency if None.
    t0 : array_like of float, optional
        The start of each trace (s after the origin time; shape source
        depth, receiver depth, distance), in place of ``t_start`` and
        ``t_reduce``. It must come at least `MIN_LEAD_PERIODS` periods of
        ``max_frequency`` before the trace's first P arrival (`p_times()`).
    gradients : bool, default False
        The model rows are QSEIS's nodes (see above), not layers.
    t_start, t_reduce : float, optional
        Start of each trace in s after the origin time at distance zero,
        and the reduction velocity (m/s; 0 for none): a trace at distance
        r starts at ``t_start + r / t_reduce``. In place of ``t0``, with
        the same condition.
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
        For bad values, a trace starting too late, a window in which no
        wave arrives, or a size above `LIMITS`.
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
    starts = _starts(t0, sd, rd, d, params)
    default = duration is None
    if default:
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
    # A default duration rounds up, so that the window reaches the
    # slowest wave.
    n = max(2, (math.ceil(samples) if default else round(samples)) + 1)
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
    velocity_model,
    *,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float | None = None,
    flat_earth: bool = False,
    gradients: bool = False,
    gradient_resolution: Sequence[float] | None = None,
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
    sampling_rate : float, optional
        Hz: the times are those `compute_arrays()` checks at this rate,
        through the sublayers it cuts gradients into. If None, gradients
        are cut into sublayers at most 1 % apart.
    flat_earth : bool, default False
        Trace the rays through the flattened model, as QSEIS computes it
        (which makes gradients of the layers).
    gradients : bool, default False
        The model rows are QSEIS's nodes (`compute_arrays()`), not layers.
    gradient_resolution : sequence of float, optional
        As for `compute()`.

    Returns
    -------
    numpy.ndarray
        Seconds after the origin time: shape (source depth, receiver depth,
        distance).

    Notes
    -----
    The direct wave and the head waves along every interface above and
    below the source and receiver (`seis.greens` shares this first arrival
    among its engines), through the layers QSEIS computes.
    """
    table = _model_table(velocity_model)
    sd = _axis(source_depths, "source_depths")
    rd = _axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    d = _axis(distances, "distances")
    model = [np.ascontiguousarray(table[c].to_numpy()) for c in MODEL_COLUMNS]
    dt = None
    if sampling_rate is not None:
        rate = float(sampling_rate)
        if not (math.isfinite(rate) and rate > 0):
            raise ValueError(f"sampling_rate must be positive and finite, not {rate}")
        dt = 1.0 / rate
    return _qseis.first_p_times(
        model,
        sd,
        rd,
        d,
        dt=dt,
        layers=not gradients,
        flat_earth=bool(flat_earth),
        gradient_resolution=gradient_resolution,
    )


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
        The top of the flat band (Hz), the same for every block: a
        half-cosine taper takes the response to zero between it and twice
        it, with the same padding of the transform as `seis.greens.hspec96`
        (at least 128 periods of it, up to 65,536 samples, and long enough
        that undoing the damping at the end of the latest window amplifies
        by at most 10).
        At most half each block's Nyquist frequency (a sampling rate of 4
        times it, `MAX_FREQUENCY_FRACTION`), and its default there; at
        least one frequency step of the padded transform. Each block
        records it as given; with ``legacy_qseis`` it follows from the
        wavelet instead.
    lead : float, optional
        Seconds from each trace's first sample to its first P arrival
        (`p_times()`), the same for every trace of the store: the
        band-limited response rings before the arrival. If None,
        `LEAD_PERIODS` periods of the lowest ``max_frequency`` of the
        blocks; at least `MIN_LEAD_PERIODS` of them, as the traces lose
        whatever rings before their first sample. Stores to be joined by
        `seis.greens.concat()` need the same lead. With ``legacy_qseis``,
        the longest wavelet's duration if None, at least half of it.
    sw_algorithm : int, optional
        Number of QSEIS's differential transforms (0 to 4), which speed up
        the convergence of the wavenumber integral; only with
        ``legacy_qseis``, to reproduce QSEIS. They are off by factors near
        the source and, for forces, by tens of percent at regional
        distances, in QSEIS too. 0, the default, is the plain sum.
    slowness_window : sequence of 4 float, optional
        Slowness cut-offs (s/m) with cosine tapers from the first to the
        second and from the third to the fourth; all zero for the full
        wave field.
    wavenumber_sampling : float, optional
        Wavenumber sampling relative to the spatial Nyquist rate of the
        largest source-receiver distance (at least 1). The wavenumber sum
        repeats the source on rings ``2π / dk`` apart, whose waves and
        static field reach the receivers. If None, the default, the step
        follows from the windows, as `seis.greens.hspec96` chooses
        ``xleng``: the first image arrives after enough FFT periods past
        the latest window's end to damp it by 1e-3 (three at the default
        ``aliasing_suppression``, ten at 0.5), and whole-space traces of
        6, 30 and 140 s stay within 2 % of their peak. A fixed value holds only for windows
        about as long as the travel time: 10 erred by 15 % at 30 s and
        68 % at 140 s, QSEIS's usual 2.5 by 20 % at 6 s. The cost grows in
        proportion. With ``legacy_qseis``, None is 10: QSEIS has no
        automatic step.
    aliasing_suppression : float, optional
        Factor (0 to 1, exclusive) by which waves wrapped around from
        after the FFT period are damped at its start. The period is padded
        past the window to reach each trace's settling time (three times the
        slowest wave's travel time over the source-receiver distance), so
        that what wraps around is the settled response.
    filter_surface_effects : int, optional
        0 with the free surface; 1 without it (the top layer continues
        upward, so a homogeneous model is a whole space); 2 without it but
        with a surface receiver's amplitude corrected.
    wavelet_duration_samples : float, optional
        With ``legacy_qseis`` only: the duration τ of QSEIS's wavelet in
        samples (at least 1; 4 if None), in place of ``max_frequency``. A
        block's ``max_frequency`` is then ``MAX_FREQUENCY_TAU / τ``, where
        the wavelet attenuates by 2 %.
    flat_earth : bool, optional
        Apply the flat-earth transformation for a spherical Earth.
    gradient_resolution : sequence of 3 float, optional
        For models with gradients (`compute_arrays()`): how finely a
        gradient is cut into homogeneous sublayers, as the change of vp, vs
        and density per sublayer (fractions). A gradient is cut no finer
        than a quarter of the shortest wavelength, so the change can be
        larger in thin gradients.
    legacy_qseis : bool, optional
        Band-limit with QSEIS's wavelet (a normalised squared half-sine)
        at real frequencies and cut the near field as QSEIS does, for
        comparisons with the original. The wavelet is then weighted by the
        undamping of the complex frequencies, so static displacements come
        out too large: a whole-space transverse force's by over 20 % with
        a 20-sample wavelet and by over 80 % with 40 samples and
        ``aliasing_suppression`` 0.01. A wavelet shorter than 4 samples
        rings at the Nyquist frequency, where its spectrum is cut. Off by
        default.

    Returns
    -------
    seis.greens.Store
        One block per sampling rate and duration; each trace starts
        ``lead`` before its P arrival, and its ``static`` is its last
        sample. The samples are point samples of the band-limited step
        response. The model is the table, the parameters every control,
        ``lead``, ``max_frequency`` and the blocks' distances and
        sampling.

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
    if max_frequency is not None:
        max_frequency = float(max_frequency)
    _qseis.check_params(max_frequency=max_frequency, **params)
    table = _model_table(velocity_model)
    sd = _axis(source_depths, "source_depths")
    rd = _axis([0.0] if receiver_depths is None else receiver_depths, "receiver_depths")
    d = _axis(distances, "distances")
    groups = rate_groups(d, sampling_rate, duration)
    lowest = min(rate for _, rate, _ in groups)
    if params.get("legacy_qseis"):
        # QSEIS's wavelet, the longest of the blocks, reaches half its
        # duration before an arrival.
        samples = params.get("wavelet_duration_samples", _qseis.LEGACY_WAVELET_SAMPLES)
        tau = samples / lowest
        shortest, default, what = 0.5 * tau, tau, "half the longest wavelet"
    else:
        # The lowest max_frequency of the blocks.
        fmax = (
            MAX_FREQUENCY_FRACTION * lowest if max_frequency is None else max_frequency
        )
        shortest, default = MIN_LEAD_PERIODS / fmax, LEAD_PERIODS / fmax
        what = f"{MIN_LEAD_PERIODS:g} / max_frequency"
    lead = default if lead is None else float(lead)
    if not (math.isfinite(lead) and lead >= shortest):
        raise ValueError(
            f"lead must be at least {what}, {shortest:g} s (the band-limited "
            f"response rings before the first arrival), not {lead}"
        )
    model = {c if c != "top" else "depth": table[c].to_numpy() for c in MODEL_COLUMNS}
    blocks, sampling = [], []
    for idx, rate, dur in groups:
        # The first P through the sublayers of the block's runs.
        tp = p_times(
            table,
            source_depths=sd,
            distances=d[idx],
            receiver_depths=rd,
            sampling_rate=rate,
            flat_earth=bool(params.get("flat_earth", False)),
            gradient_resolution=params.get("gradient_resolution"),
        )
        arrays = compute_arrays(
            **model,
            source_depths=sd,
            distances=d[idx],
            receiver_depths=rd,
            sampling_rate=rate,
            duration=dur,
            components=components,
            max_frequency=max_frequency,
            t0=tp - lead,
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
