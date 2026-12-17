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

__all__ = [
    "COMPONENTS",
    "DEFAULTS",
    "LIMITS",
    "MAX_FREQUENCY_TAU",
    "compute",
    "compute_arrays",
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

#: The basis components, in the order `compute()` gives them by default.
COMPONENTS = tuple(_qseis.COMPONENTS)

#: The columns of a model table.
MODEL_COLUMNS = ("top", "vp", "vs", "density", "qp", "qs")

#: The engine name of the blocks.
ENGINE = "qseis"

_PARAMS = tuple(DEFAULTS)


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
    gradients : bool, default False
        The model rows are QSEIS's nodes (see above), not layers.
    **controls
        QSEIS's controls (``t_start``, ``t_reduce``, ``sw_algorithm``,
        ``slowness_window``, ``wavenumber_sampling``,
        ``aliasing_suppression``, ``filter_surface_effects``,
        ``wavelet_duration_samples``, ``flat_earth``,
        ``gradient_resolution``, ``legacy_qseis``), as for `compute()`.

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
    rate = float(sampling_rate)
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError(f"sampling_rate must be positive and finite, not {rate}")
    dt = 1.0 / rate
    if max_frequency is not None:
        params["wavelet_duration_samples"] = _wavelet_samples(
            max_frequency, rate, params
        )
    if duration is None:
        duration = _default_duration(model, sd, rd, d, params)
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
    out = _qseis.compute(model, sd, rd, d, names, dt, n, layers=not gradients, **params)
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
    highest = MAX_FREQUENCY_TAU * rate / 2.0
    if not (math.isfinite(fmax) and 0 < fmax <= highest):
        raise ValueError(
            f"max_frequency must be positive and at most {highest:.6g} Hz "
            f"({MAX_FREQUENCY_TAU / 2:.4f} times the sampling rate: a wavelet of "
            f"two samples), not {fmax}"
        )
    return MAX_FREQUENCY_TAU * rate / fmax


def _default_duration(model, sd, rd, d, params) -> float:
    """Time for the slowest wave to cross the largest source-receiver
    distance, plus a quarter, less the start of the window."""
    vp, vs = model[1], model[2]
    slowest = float(np.min(np.where(vs > 0.05 * vp, vs, vp)))
    if not (math.isfinite(slowest) and slowest > 0):
        raise ValueError("vp and vs must be positive")
    dz = max(abs(sd[-1] - rd[0]), abs(rd[-1] - sd[0]))
    arrival = 1.25 * np.hypot(d, dz) / slowest
    t_start = float(params.get("t_start", DEFAULTS["t_start"]))
    t_reduce = float(params.get("t_reduce", DEFAULTS["t_reduce"]))
    start = t_start + (d / t_reduce if t_reduce > 0 else 0.0)
    return float(np.max(arrival - start))


def _per_distance(value, distances: np.ndarray, name: str) -> np.ndarray:
    """``value`` (a number, a function of the distances, or one value per
    distance) at each distance; NaN for None."""
    n = len(distances)
    if value is None:
        return np.full(n, np.nan)
    if callable(value):
        out = np.asarray(value(distances.copy()), dtype=np.float64)
        if out.shape == ():
            out = np.full(n, float(out))
    elif np.ndim(value) == 0:
        out = np.full(n, float(value))
    else:
        out = np.asarray(value, dtype=np.float64)
    if out.shape != (n,):
        raise ValueError(f"{name} must give one value per distance")
    if not np.all(np.isfinite(out) & (out > 0)):
        raise ValueError(f"{name} must be positive and finite")
    return out


def _groups(distances, sampling_rate, duration):
    """The distances of each (sampling rate, duration), in order of first
    distance."""
    rates = _per_distance(sampling_rate, distances, "sampling_rate")
    durations = _per_distance(duration, distances, "duration")
    groups: dict[tuple[float, float | None], list[int]] = {}
    for i, (rate, dur) in enumerate(
        zip(rates.tolist(), durations.tolist(), strict=True)
    ):
        groups.setdefault((rate, None if math.isnan(dur) else dur), []).append(i)
    return [(np.array(idx), rate, dur) for (rate, dur), idx in groups.items()]


def _block(arrays: dict) -> xr.DataArray:
    """A block of a layered store: float32 and read-only, dims
    ``(source_depth, receiver_depth, distance, component, time)``."""
    data = arrays["data"].astype(np.float32)
    data.flags.writeable = False
    n = data.shape[-1]
    t0 = arrays["t0"].copy()
    static = arrays["static"].copy()
    t0.flags.writeable = static.flags.writeable = False
    dims3 = ("source_depth", "receiver_depth", "distance")
    return xr.DataArray(
        data,
        dims=(*dims3, "component", "time"),
        coords={
            "source_depth": arrays["source_depths"],
            "receiver_depth": arrays["receiver_depths"],
            "distance": arrays["distances"],
            "component": list(arrays["components"]),
            "time": np.arange(n) * arrays["dt"],
            "t0": (dims3, t0),
            "static": ((*dims3, "component"), static),
        },
        attrs={
            "geometry": "layered",
            "max_frequency": float(arrays["max_frequency"]),
            "quantity": "displacement",
            "source": "step",
            "engine": ENGINE,
        },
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
) -> list[xr.DataArray]:
    """
    Compute Green's functions of a layered model with QSEIS.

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
    sampling_rate : float, callable or array_like
        Hz: a number, a function of a distance array giving one rate per
        distance, or one rate per distance. The distances of each rate
        and duration form one block.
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
        `MAX_FREQUENCY_TAU`/2 times a block's sampling rate (a wavelet of
        two samples). If None, the wavelet is ``wavelet_duration_samples``
        long and ``max_frequency`` follows from it (by default, about
        0.044 times the sampling rate).
    t_start : float, optional
        Start of each trace in s after the origin time (QSEIS's
        ``t_start``), at distance zero with ``t_reduce``. The traces are
        integrated from their start, so it must come before the first
        arrival; a start after the P wave along the straight path raises.
    t_reduce : float, optional
        Reduction velocity (m/s): a trace at distance r starts at
        ``t_start + r / t_reduce``; 0 for none.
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
        Duration τ of QSEIS's wavelet in samples (at least 2), in place of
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
    list of xarray.DataArray
        One block per sampling rate and duration: float32, read-only, dims
        ``(source_depth, receiver_depth, distance, component, time)``,
        ``time`` the lag from the non-dimensional coordinate ``t0`` (s
        after the origin time), the non-dimensional coordinate ``static``
        (each trace's last sample, its value after the window), and the
        attributes ``geometry``, ``max_frequency``, ``quantity``
        (``"displacement"``), ``source`` (``"step"``) and ``engine``.

    Raises
    ------
    ValueError
        For bad values, a model without density or Q, a window in which no
        wave arrives, or a size above `LIMITS`.

    Notes
    -----
    The parameters left None take `DEFAULTS`. QSEIS computes one
    source and receiver depth at a time, over all distances of a block;
    each runs in parallel over frequencies.

    Examples
    --------
    ```python
    import pandas as pd
    from seis import greens

    model = pd.DataFrame({
        "top": [0.0, 2000.0], "vp": [4000.0, 6000.0], "vs": [2300.0, 3500.0],
        "density": [2500.0, 2800.0], "qp": [200.0, 500.0], "qs": [100.0, 250.0],
    })
    blocks = greens.qseis.compute(
        model, source_depths=[5000.0], distances=[10000.0, 20000.0],
        sampling_rate=10.0, duration=15.0,
    )
    blocks[0].sel(component="ZSS").shape  # (1, 1, 2, 151)
    ```
    """
    params = DEFAULTS.collect(locals(), _PARAMS)
    _qseis.check_params(**params)
    table = _model_table(velocity_model)
    d = _axis(distances, "distances")
    if sampling_rate is None:
        raise ValueError("sampling_rate is required")
    blocks = []
    for idx, rate, dur in _groups(d, sampling_rate, duration):
        arrays = compute_arrays(
            **{
                c if c != "top" else "depth": table[c].to_numpy() for c in MODEL_COLUMNS
            },
            source_depths=source_depths,
            distances=d[idx],
            receiver_depths=receiver_depths,
            sampling_rate=rate,
            duration=dur,
            components=components,
            max_frequency=max_frequency,
            **params,
        )
        blocks.append(_block(arrays))
    return blocks
