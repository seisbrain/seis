"""
Relative velocity change (dv/v) by coda wave interferometry (the Rust crate
``seis-dvv``): stretching, MWCS, WCC and DTW, each on waveforms and on
arrays.
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pandas as pd

from seis._seis import dvv as _dvv
from seis.citations import cite
from seis.core import _arrays, _lanes, _warn
from seis.core._params import Defaults
from seis.warnings import CycleSkippingWarning, DvvFailedWarning

DVV_DEFAULTS = Defaults(_dvv.DEFAULTS)
"""
Defaults of the keywords of each method (``"stretching"``, ``"mwcs"``,
``"wcc"``, ``"dtw"``), for its trace and array functions. ``None``
marks a keyword the caller must give (``lag_window``, WCC's ``max_dvv``
and, where the method takes them, ``window_length``, ``freqmin`` and
``freqmax``), except ``window_step``, which defaults to half
``window_length``.
"""

DVV_STATUS = MappingProxyType(dict(_dvv.STATUS))
"""Meaning of the ``status`` codes of the dv/v functions (0: measured)."""

DVV_LIMITS = MappingProxyType(dict(_dvv.LIMITS))
"""
Largest inputs of a call: ``max_dtw_cells``, the samples of a side of
the lag window times the shifts DTW searches (``2 L + 1``);
``max_spectrum_values``, the reference windows of MWCS and WCC times
the values of each one's spectrum; ``max_stretch``, the points of the
stretching grid.
"""

#: The status `seis.waveform` gives a trace that does not match the
#: reference (sampling rate, number of samples or first lag).
_MISMATCH = 6

#: The per-trace columns of each method's table, after ``seed_id``,
#: ``starttime`` and ``patch``.
_COLUMNS = {
    "stretching": ("dvv", "dvv_error", "cc", "status"),
    "mwcs": (
        "dvv",
        "dvv_error",
        "intercept",
        "coherence",
        "n_windows",
        "status",
    ),
    "wcc": ("dvv", "dvv_error", "intercept", "cc", "n_windows", "status"),
    "dtw": ("dvv", "dvv_error", "intercept", "distance", "status"),
}


def _measured(method, reference, current, sampling_rate, start_lag, params, debug):
    reference = np.ascontiguousarray(_arrays.unmasked(reference))
    current = _arrays.unmasked(current)
    if current.ndim == 1:
        current = current[np.newaxis, :]
    if params.get("lag_window") is not None:
        params["lag_window"] = tuple(float(v) for v in params["lag_window"])
    function = getattr(_dvv, method)
    out = function(
        reference,
        np.ascontiguousarray(current),
        float(sampling_rate),
        float(start_lag),
        _debug_input_addresses=debug,
        **params,
    )
    if method == "wcc" and params["max_dvv"] > out["safe_max_dvv"]:
        _warn_cycle_skipping(out, params["max_dvv"])
    return out


def _warn_cycle_skipping(out: dict, max_dvv: float) -> None:
    """One `CycleSkippingWarning` for a WCC ``max_dvv`` above the safe one,
    naming the window whose search reaches farthest past half a period."""
    lag, freq = np.abs(out["window_lag"]), out["window_frequency"]
    k = int(np.nanargmax(np.where(lag * freq > 0, lag * freq, np.nan)))
    safe = 0.995 * out["safe_max_dvv"]  # (no larger when rounded to 3 digits)
    _warn.warn(
        CycleSkippingWarning,
        f"max_dvv={max_dvv:g} allows cycle skipping: the window at lag "
        f"{lag[k]:g} s, of dominant frequency {freq[k]:.3g} Hz, is searched up to "
        f"{max_dvv * lag[k]:.3g} s, beyond half its period "
        f"({0.5 / freq[k]:.3g} s), so it can take a correlation peak a period "
        f"away; max_dvv={safe:.3g} keeps every window within half a period",
    )


def _start_lag(zero_lag, one: _lanes.Lanes) -> float:
    """The lag of the first sample of a lane, from its label or ``zero_lag``."""
    npts, sampling_rate = int(one.npts[0]), float(one.rate[0])
    assert 0 < sampling_rate < np.inf, sampling_rate  # what a lane has
    if one.lag[0]:
        if zero_lag is not None:
            raise ValueError(
                "zero_lag: the labels of the waveforms are lags, so zero lag is "
                "where the label is 0; leave zero_lag out"
            )
        # (labels are whole nanoseconds: zero lag that is so near a sample, or
        # the middle between two, is there)
        zero = -one.start[0] * sampling_rate / 1e9 * one.speed[0]
        on = round(2 * zero) / 2
        return -(on if abs(zero - on) <= sampling_rate / 1e9 else zero) / sampling_rate
    if isinstance(zero_lag, str):
        if zero_lag != "center":
            raise ValueError(
                f"zero_lag: must be a time in s after the trace start or 'center', "
                f"got {zero_lag!r}"
            )
        return -(npts - 1) / (2.0 * sampling_rate)
    value = 0.0 if zero_lag is None else float(zero_lag)
    if not np.isfinite(value):
        raise ValueError(f"zero_lag: must be finite, got {zero_lag!r}")
    return -value


def _measure(method, reference, current, zero_lag, params) -> pd.DataFrame:
    """The table of ``method`` for waveforms (see `stretching()`)."""
    if params.get("lag_window") is not None:
        params["lag_window"] = tuple(float(v) for v in params["lag_window"])
    _dvv.check_params(method, **params)
    if isinstance(reference, np.ndarray) or isinstance(current, np.ndarray):
        raise TypeError(
            f"{method}: the waveforms are arrays: {method}_arrays() takes them"
        )
    one, lanes = (_lanes.lanes(given, lags=True) for given in (reference, current))
    if len(one) != 1:
        raise ValueError(
            f"reference: must be one channel without gaps, got {len(one)} records"
        )
    fs, npts = float(one.rate[0]), int(one.npts[0])
    if (lanes.lag != one.lag[0]).any():
        raise ValueError(
            "the samples of reference and current are at lags in one and at times "
            "in the other: give both at lags, as Patch.correlate returns them, or "
            "both at times"
        )
    start_lag = _start_lag(zero_lag, one)
    match = _lanes.same_rate(lanes.rate, fs) & (lanes.npts == npts)
    # (zero lag must be at the same sample, to 1 % of one: where the rates differ
    # slightly, the first lags of long records do not agree so well)
    zero, first = (x.start * x.rate * x.speed for x in (lanes, one))
    match &= ~lanes.lag | (np.abs(zero - first) <= 1e7)
    data = np.reshape(lanes.take(match).data, (int(match.sum()), npts))
    out = _measured(method, one.data[0], data, fs, start_lag, params, False)
    # Samples that a slow clock took farther apart look like slower waves
    # (exactly 0 for clocks that ran alike).
    clock = (one.step / lanes.step)[match] - 1.0
    out["dvv"] = out["dvv"] + (1.0 + out["dvv"]) * clock
    start = lanes.start.view("datetime64[ns]")
    if lanes.lag.any():  # (the dates that were correlated)
        dates = pd.to_datetime(pd.Series(lanes.coordinate("starttime")))
        start = np.where(lanes.lag, dates.to_numpy("M8[ns]"), start)
    table = {
        "seed_id": pd.array(lanes.ids, dtype="str"),
        "starttime": start,
        "patch": lanes.patch,
    }
    for name in _COLUMNS[method]:
        values = out[name]
        fill = _MISMATCH if name == "status" else (0 if name == "n_windows" else np.nan)
        column = np.full(len(lanes), fill, dtype=values.dtype)
        column[match] = values
        table[name] = column
    frame = pd.DataFrame(table)
    _warn_failed(frame["status"].to_numpy(), method)
    return frame


def _warn_failed(status: np.ndarray, method: str) -> None:
    """One `DvvFailedWarning` counting the traces not measured, by reason."""
    failed = status != 0
    if failed.any():
        codes, counts = np.unique(status[failed], return_counts=True)
        reasons = "; ".join(
            f"{n} {DVV_STATUS[int(c)]}" for c, n in zip(codes, counts, strict=True)
        )
        _warn.warn(
            DvvFailedWarning,
            f"{int(failed.sum())} of {len(status)} current trace(s) without a {method} "
            f"dv/v: {reasons}",
        )


@cite("snieder2002", "lobkis2003", "sensschonfelder2006", "weaver2011")
def stretching_arrays(
    reference,
    current,
    sampling_rate,
    *,
    start_lag: float = 0.0,
    lag_window: tuple[float, float] | None = None,
    side: str | None = None,
    max_dvv: float | None = None,
    n_stretch: int | None = None,
    freqmin: float | None = None,
    freqmax: float | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    r"""
    dv/v by stretching, on arrays. See `stretching()` for the method and
    the keywords.

    Parameters
    ----------
    reference : numpy.ndarray
        The reference waveform, 1-D float64 (read without a copy).
    current : numpy.ndarray
        The current waveforms, 2-D (one per row; a 1-D array is one row),
        as long as ``reference`` (float64 C-contiguous arrays are read
        without a copy).
    sampling_rate : float
        Samples per second (Hz).
    start_lag : float, default 0.0
        The lag of the first sample (s): sample ``i`` is at lag
        ``start_lag + i / sampling_rate``; ``-max_lag`` for a correlation
        function of lags ``-max_lag..max_lag``.
    lag_window : tuple of float
        As for `stretching()`.
    side : str
        As for `stretching()`.
    max_dvv, freqmin, freqmax : float
        As for `stretching()`.
    n_stretch : int
        As for `stretching()`.

    Returns
    -------
    dict
        One numpy array per key, one value per current trace: ``dvv``,
        ``dvv_error``, ``cc`` and ``status`` (`DVV_STATUS`); NaN where
        ``status`` is not 0.

    Raises
    ------
    ValueError
        Invalid parameters or inputs (lengths, a lag window outside the
        traces, a non-finite or constant reference). Bad data in a current
        trace fails that trace only (``status``).

    Notes
    -----
    ``dvv`` is the stretch $\varepsilon$ whose resampled current trace
    $u(t / (1 + \varepsilon))$ best correlates with the reference, so that
    $u(t) \approx u_{\mathrm{ref}}(t (1 + \mathrm{d}v/v))$; see
    `stretching()`.
    """
    params = DVV_DEFAULTS["stretching"].collect(locals(), _NAMES["stretching"])
    return _measured(
        "stretching",
        reference,
        current,
        sampling_rate,
        start_lag,
        params,
        _debug_input_addresses,
    )


@cite("snieder2002", "lobkis2003", "sensschonfelder2006", "weaver2011")
def stretching(
    reference,
    current,
    *,
    zero_lag: float | str | None = None,
    lag_window: tuple[float, float] | None = None,
    side: str | None = None,
    max_dvv: float | None = None,
    n_stretch: int | None = None,
    freqmin: float | None = None,
    freqmax: float | None = None,
) -> pd.DataFrame:
    r"""
    Relative velocity change (dv/v) of current waveforms by stretching.

    A homogeneous velocity change ``dv/v`` scales every lag of the coda:
    the current waveform is the reference with its lag axis stretched,
    ``current(t) = reference(t (1 + dv/v))``. The current trace is
    resampled at ``t / (1 + e)`` for trial values ``e`` (linear
    interpolation) and correlated with the reference over the lag window;
    the ``e`` of the largest correlation coefficient is dv/v (Lobkis and
    Weaver, 2003; Sens-Schönfelder and Wegler, 2006). A grid of
    ``n_stretch`` values over ``[-max_dvv, max_dvv]`` brackets it and a
    golden-section search refines it between the grid's neighbours.

    Parameters
    ----------
    reference : obspy.Trace, Patch or Spool
        The reference waveform, one channel without gaps: a stack of noise
        correlation functions or a repeating event's coda, filtered to
        ``freqmin``-``freqmax``. A trace, or a `seis.Patch` or `seis.Spool`
        (anything `seis.spool()` reads). The samples of a patch are at
        times or at lags: the ``lag_time`` of `seis.Patch.correlate()` with
        one source, or a ``time`` of numbers (s) or time differences. Zero
        lag is where the label is 0.
    current : obspy.Stream, Patch or Spool
        The current waveforms, prepared like the reference; each must have
        its sampling rate, number of samples and, at lags, first lag (others
        get ``status`` 6). A trace with gaps is split at them.
    zero_lag : float or str, default 0
        Where zero lag is in every trace: the time after its start (s;
        0 for codas cut at their origin times), or ``"center"``, its
        middle sample (a correlation function of symmetric lags). Refused
        for patches at lags, whose labels say it.
    lag_window : tuple of float
        ``(min_lag, max_lag)``, the lags measured (s, ``0 <= min_lag <
        max_lag``), required: the coda after the direct waves, before the
        noise.
    side : str, default "causal"
        ``"causal"``, lags ``min_lag..max_lag``; ``"acausal"``, lags
        ``-max_lag..-min_lag``; ``"both"``, both sides together (a
        correlation function; needs ``min_lag > 0``).
    max_dvv : float, default 0.1
        The largest ``|dv/v|`` searched; a best stretch at it is not a
        measurement (``status`` 4).
    n_stretch : int, optional
        Points of the grid over ``[-max_dvv, max_dvv]``. By default an odd
        number (the grid holds 0) whose step is at most ``1 / (4 freqmax
        t_max)`` for the largest lag ``t_max``: a coarser grid can miss the
        coefficient's central peak and find a side lobe. At most
        ``DVV_LIMITS["max_stretch"]``.
    freqmin, freqmax : float
        The band the traces were filtered to (Hz), required, for the error.

    Returns
    -------
    pandas.DataFrame
        One row per current trace (or part between gaps): ``seed_id``,
        ``starttime`` (``datetime64[ns]``; that of what was correlated for
        correlations, NaT where they do not tell), ``patch`` (the place
        of the row's patch in ``seis.spool(current)``, from 0), ``dvv`` (a
        fraction, positive for faster waves), ``dvv_error`` (the rms error of
        Weaver et al., 2011, eq. 20, from ``cc``, the band and the lag
        window), ``cc`` (the correlation coefficient at the best stretch) and
        ``status`` (`DVV_STATUS`); NaN where ``status`` is not 0.

    Warns
    -----
    DvvFailedWarning
        Current traces not measured, counted by status.

    Notes
    -----
    Stretching suits small changes measured on broadband codas. It assumes
    one homogeneous change over the whole lag window; for changes that
    vary with lag or frequency, see `mwcs()`, `wcc()` and `dtw()`. The
    traces are measured as given: filter, and for noise, correlate and
    stack, before. Current traces run in parallel in Rust; the results do
    not depend on the number of threads. Where the times of the samples show
    that a clock drifted, dv/v is that of the waves without the drift.

    With $r_i$ the reference at the lags $t_i$ (s) of the lag window and
    $v_i(\varepsilon) = u_{\mathrm{cur}}(t_i / (1 + \varepsilon))$ the
    current trace, dv/v is the $\varepsilon$ that maximizes Pearson's
    coefficient $C(\varepsilon)$ of $r_i$ and $v_i(\varepsilon)$, and its
    error is

    $$
    \sigma = \frac{\sqrt{1 - X^2}}{2X}
      \sqrt{\frac{6\sqrt{\pi/2}\;T}{\omega_c^2\,(t_2^3 - t_1^3)}},
    $$

    where $X$ is ``cc``, $T = 1/(f_{\max} - f_{\min})$ (s),
    $\omega_c = \pi (f_{\max} + f_{\min})$ (rad/s), and $t_1$, $t_2$ the
    smallest and largest lags (s) of the window (summed over the sides for
    ``side="both"``). Mikesell et al. (2015) stretch the current trace as
    $u_{\mathrm{cur}}(t(1 + \epsilon))$ with $\epsilon = -\mathrm{d}v/v$,
    the same to first order. See
    [About waveform processing](../about/waveform.qmd#method).

    Examples
    --------
    A synthetic coda and its copy 0.4 % faster:

    ```python
    import seis.waveform as wf
    from seis import examples

    reference, current = examples.make_dvv_pair(dvv=0.004)
    table = wf.stretching(reference, current, lag_window=(10.0, 60.0),
                          freqmin=0.5, freqmax=2.0)
    print(table["dvv"].round(4).tolist())  # [0.004]
    ```
    """
    params = DVV_DEFAULTS["stretching"].collect(locals(), _NAMES["stretching"])
    return _measure("stretching", reference, current, zero_lag, params)


@cite("snieder2002", "poupinet1984", "clarke2011", "lecocq2014")
def mwcs_arrays(
    reference,
    current,
    sampling_rate,
    *,
    start_lag: float = 0.0,
    lag_window: tuple[float, float] | None = None,
    side: str | None = None,
    window_length: float | None = None,
    window_step: float | None = None,
    freqmin: float | None = None,
    freqmax: float | None = None,
    smoothing_half_window: int | None = None,
    min_coherence: float | None = None,
    max_delay_error: float | None = None,
    max_dvv: float | None = None,
    fit_intercept: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    r"""
    dv/v by the moving-window cross-spectrum (MWCS), on arrays. See `mwcs()`
    for the method and the keywords.

    Parameters
    ----------
    reference : numpy.ndarray
        The reference waveform, 1-D float64 (read without a copy).
    current : numpy.ndarray
        The current waveforms, 2-D (one per row; a 1-D array is one row),
        as long as ``reference`` (float64 C-contiguous arrays are read
        without a copy).
    sampling_rate : float
        Samples per second (Hz).
    start_lag : float, default 0.0
        The lag of the first sample (s).
    lag_window : tuple of float
        As for `mwcs()`.
    side : str
        As for `mwcs()`.
    window_length, window_step, freqmin, freqmax : float
        As for `mwcs()`.
    smoothing_half_window : int
        As for `mwcs()`.
    min_coherence, max_delay_error, max_dvv : float
        As for `mwcs()`.
    fit_intercept : bool
        As for `mwcs()`.

    Returns
    -------
    dict
        Per current trace: ``dvv``, ``dvv_error``, ``intercept`` (s),
        ``coherence``, ``n_windows`` and ``status`` (`DVV_STATUS`). Per
        window: ``window_lag`` (s, its central lag). Per current trace and
        window (2-D): ``delay`` (s, positive when the current waveform
        arrives later), ``delay_error`` (s), ``window_coherence`` and
        ``used`` (bool, the window passed the selection and was fitted).

    Raises
    ------
    ValueError
        Invalid parameters or inputs. Bad data in a current trace fails that
        trace only (``status``).

    Notes
    -----
    ``dvv`` is $-b$ for the least-squares line $y = a + b\,t$ through each
    window's ``delay`` $y$ (s) at its ``window_lag`` $t$ (s), weighted by
    ``1 / delay_error**2`` (the error at least ``1e-9 / sampling_rate``),
    and ``intercept`` is $a$; see `mwcs()`.
    """
    params = DVV_DEFAULTS["mwcs"].collect(locals(), _NAMES["mwcs"])
    return _measured(
        "mwcs",
        reference,
        current,
        sampling_rate,
        start_lag,
        params,
        _debug_input_addresses,
    )


@cite("snieder2002", "poupinet1984", "clarke2011", "lecocq2014")
def mwcs(
    reference,
    current,
    *,
    zero_lag: float | str | None = None,
    lag_window: tuple[float, float] | None = None,
    side: str | None = None,
    window_length: float | None = None,
    window_step: float | None = None,
    freqmin: float | None = None,
    freqmax: float | None = None,
    smoothing_half_window: int | None = None,
    min_coherence: float | None = None,
    max_delay_error: float | None = None,
    max_dvv: float | None = None,
    fit_intercept: bool | None = None,
) -> pd.DataFrame:
    r"""
    Relative velocity change (dv/v) by the moving-window cross-spectrum (MWCS).

    The lag window is cut into windows of ``window_length``,
    ``window_step`` apart. In each, the delay of the current waveform is
    the slope of the cross-spectrum phase against angular frequency over
    ``freqmin``-``freqmax`` (Poupinet et al., 1984), fitted with the
    coherence weights and error of Clarke et al. (2011); dv/v is minus the
    slope of the delays against lag, a weighted least-squares line through
    the windows that pass the selection (as MSNoise before 2.0 and
    SeisDvv.jl).

    Parameters
    ----------
    reference : obspy.Trace, Patch or Spool
        The reference waveform (see `stretching()`).
    current : obspy.Stream, Patch or Spool
        The current waveforms (see `stretching()`).
    zero_lag : float or str, default 0
        Where zero lag is in every trace (see `stretching()`).
    lag_window : tuple of float
        ``(min_lag, max_lag)`` (s), required (see `stretching()`).
    side : str, default "causal"
        ``"causal"``, ``"acausal"`` or ``"both"`` (see `stretching()`).
    window_length : float
        Length of the moving windows (s), required: several periods of
        ``freqmin``.
    window_step : float, optional
        Step between windows (s); half ``window_length`` by default.
    freqmin, freqmax : float
        The band of the phase fit (Hz), required.
    smoothing_half_window : int, default 5
        Half width, in frequencies of the zero-padded windows, of the
        moving mean that smooths the cross and power spectra.
    min_coherence : float, default 0.65
        Windows of a lower mean coherence over the band are not fitted.
    max_delay_error : float, default 0.1
        Windows whose delay error exceeds this (s) are not fitted.
    max_dvv : float, default 0.1
        Windows whose ``|delay / lag|`` exceeds this are not fitted.
    fit_intercept : bool, default True
        Fit the delays with an intercept (a shift common to all lags, such
        as a clock error), or through the origin (``intercept`` 0).

    Returns
    -------
    pandas.DataFrame
        One row per current trace (or part between gaps): ``seed_id``,
        ``starttime``, ``patch``, ``dvv``, ``dvv_error`` (the standard error
        of the slope), ``intercept`` (s, the delay at zero lag), ``coherence`` (the
        mean of the fitted windows), ``n_windows`` (fitted) and ``status``
        (`DVV_STATUS`). `mwcs_arrays()` also gives each window's delay.

    Warns
    -----
    DvvFailedWarning
        Current traces not measured, counted by status.

    Notes
    -----
    MWCS measures delays in a frequency band, and the delays it fits show
    whether the change is homogeneous (a line through the origin) or not.
    Each window's spectrum is that of the window detrended and tapered
    (a Hann taper over 85 % of it), zero-padded to four times the next
    power of two of its length.

    In a window, with $\phi_j$ the unwrapped phase of the smoothed
    cross-spectrum $F_{\mathrm{ref}} F^{*}_{\mathrm{cur}}$ at the angular
    frequencies $\omega_j = 2\pi f_j$ (rad/s) of the band, $C_j$ the
    coherence (at most 0.99 here) and $|X_j|$ the smoothed cross-spectral
    amplitude (Clarke et al., 2011, eqs. A1-A8),

    $$
    w_j = \sqrt{\frac{C_j^2}{1 - C_j^2}\sqrt{|X_j|}}, \qquad
    \delta t = \frac{\sum_j w_j \omega_j \phi_j}{\sum_j w_j \omega_j^2},
    \qquad
    e_{\delta t}^2 = \sum_j \left(\frac{w_j \omega_j}
      {\sum_i w_i \omega_i^2}\right)^2
      \frac{\sum_j (\phi_j - \delta t\,\omega_j)^2}{N - 1},
    $$

    where $N$ is the number of frequencies in the band. The selected
    windows' delays $\delta t_k$ (s) at their central lags $t_k$ (s) are
    fitted as $\delta t_k = a + b\,t_k$ with weights $1/e_{\delta t,k}^2$
    (eqs. A10-A11; $e_{\delta t,k}$ at least $10^{-9}/f_s$ for the sampling
    rate $f_s$), and $\mathrm{d}v/v = -b$. ``dvv_error`` scales the
    covariance of $b$ by the weighted residual variance
    $\sum_k p_k r_k^2 / (N_w - 2)$ (weights $p_k$, residuals
    $r_k = \delta t_k - a - b\,t_k$, $N_w$ windows; $N_w - 1$ without the
    intercept), as MSNoise, which Clarke et al.'s eq. A12 leaves out. See
    [About waveform processing](../about/waveform.qmd#method).

    Examples
    --------
    ```python
    import seis.waveform as wf
    from seis import examples

    reference, current = examples.make_dvv_pair(dvv=0.004)
    table = wf.mwcs(reference, current, lag_window=(10.0, 60.0),
                    window_length=10.0, freqmin=0.5, freqmax=2.0)
    print(table["dvv"].round(3).tolist())  # [0.004]
    ```
    """
    params = DVV_DEFAULTS["mwcs"].collect(locals(), _NAMES["mwcs"])
    return _measure("mwcs", reference, current, zero_lag, params)


@cite("snieder2002", "mikesell2015", "cespedes1995")
def wcc_arrays(
    reference,
    current,
    sampling_rate,
    *,
    start_lag: float = 0.0,
    lag_window: tuple[float, float] | None = None,
    side: str | None = None,
    window_length: float | None = None,
    window_step: float | None = None,
    max_dvv: float | None = None,
    fit_intercept: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    r"""
    dv/v by windowed cross-correlation (WCC), on arrays. See `wcc()` for the
    method and the keywords.

    Parameters
    ----------
    reference : numpy.ndarray
        The reference waveform, 1-D float64 (read without a copy).
    current : numpy.ndarray
        The current waveforms, 2-D (one per row; a 1-D array is one row),
        as long as ``reference`` (float64 C-contiguous arrays are read
        without a copy).
    sampling_rate : float
        Samples per second (Hz).
    start_lag : float, default 0.0
        The lag of the first sample (s).
    lag_window : tuple of float
        As for `wcc()`.
    side : str
        As for `wcc()`.
    window_length, window_step : float
        As for `wcc()`.
    max_dvv : float
        As for `wcc()`.
    fit_intercept : bool
        As for `wcc()`.

    Returns
    -------
    dict
        Per current trace: ``dvv``, ``dvv_error``, ``intercept`` (s),
        ``cc``, ``n_windows`` and ``status`` (`DVV_STATUS`). Per window:
        ``window_lag`` (s). Per current trace and window (2-D): ``delay``
        (s, positive when the current waveform arrives later; NaN for a
        window without a positive correlation), ``window_cc``,
        ``at_bound`` (bool, the delay lies beyond the window's search
        bound, ``max_dvv`` times ``window_lag``, so the peak within it sits
        at the bound) and ``used`` (bool, the window was fitted: a finite
        delay not ``at_bound``, of a measured trace). Per window:
        ``window_frequency`` (Hz, the mean frequency of the power spectrum
        of the reference's tapered window; NaN without energy). A float:
        ``safe_max_dvv``, the largest ``max_dvv`` that keeps every window's
        search within half a period (see `wcc()`).

    Raises
    ------
    ValueError
        Invalid parameters or inputs. Bad data in a current trace fails that
        trace only (``status``).

    Warns
    -----
    CycleSkippingWarning
        ``max_dvv`` is above ``safe_max_dvv``.

    Notes
    -----
    ``dvv`` is $-b$ for the least-squares line $y = a + b\,t$ through the
    ``delay`` $y$ (s) of each ``used`` window at its ``window_lag`` $t$
    (s), and ``intercept`` is $a$; see `wcc()`.
    """
    params = DVV_DEFAULTS["wcc"].collect(locals(), _NAMES["wcc"])
    return _measured(
        "wcc",
        reference,
        current,
        sampling_rate,
        start_lag,
        params,
        _debug_input_addresses,
    )


@cite("snieder2002", "mikesell2015", "cespedes1995")
def wcc(
    reference,
    current,
    *,
    zero_lag: float | str | None = None,
    lag_window: tuple[float, float] | None = None,
    side: str | None = None,
    window_length: float | None = None,
    window_step: float | None = None,
    max_dvv: float | None = None,
    fit_intercept: bool | None = None,
) -> pd.DataFrame:
    r"""
    Relative velocity change (dv/v) by windowed cross-correlation (WCC).

    The lag window is cut into windows of ``window_length``,
    ``window_step`` apart. In each, the delay of the current waveform is
    the lag of the largest positive value of the cross-correlation of the
    detrended, Hann-tapered windows (Snieder et al., 2002) within
    ``max_dvv`` times the window's central lag, refined between samples by
    a cosine through the peak and its neighbours; dv/v is minus the slope
    of the delays against lag (least squares).

    Parameters
    ----------
    reference : obspy.Trace, Patch or Spool
        The reference waveform (see `stretching()`).
    current : obspy.Stream, Patch or Spool
        The current waveforms (see `stretching()`).
    zero_lag : float or str, default 0
        Where zero lag is in every trace (see `stretching()`).
    lag_window : tuple of float
        ``(min_lag, max_lag)`` (s), required (see `stretching()`).
    side : str, default "causal"
        ``"causal"``, ``"acausal"`` or ``"both"`` (see `stretching()`).
    window_length : float
        Length of the moving windows (s), required.
    window_step : float, optional
        Step between windows (s); half ``window_length`` by default.
    max_dvv : float
        The largest change to look for, such as 0.01, required: each window's
        delay is searched within ``max_dvv`` times its central lag (``inf``:
        every lag of the window), and a window whose delay exceeds that bound
        is not fitted. One that lets a window reach a peak a period away
        warns (see Notes).
    fit_intercept : bool, default True
        Fit the delays with an intercept, or through the origin.

    Returns
    -------
    pandas.DataFrame
        One row per current trace (or part between gaps): ``seed_id``,
        ``starttime``, ``patch``, ``dvv``, ``dvv_error`` (the standard error
        of the slope), ``intercept`` (s), ``cc`` (the mean coefficient of the fitted
        windows), ``n_windows`` (fitted) and ``status`` (`DVV_STATUS`).
        `wcc_arrays()` also gives each window's delay, coefficient and whether
        it was fitted.

    Warns
    -----
    DvvFailedWarning
        Current traces not measured, counted by status.
    CycleSkippingWarning
        ``max_dvv`` lets a window's search reach a peak a period away. The
        message says which value does not.

    Notes
    -----
    A window's delay is ambiguous by whole periods once it exceeds half a
    period (cycle skipping), so WCC, like MWCS, suits delays smaller than
    that across the lag window. The search bound $\beta_k$ of window $k$ is
    ``max_dvv`` times its central lag $|t_k|$; a window whose delay exceeds
    it (``at_bound`` in `wcc_arrays()`) is left out of the fit, as `mwcs()`
    leaves out windows whose delay exceeds ``max_dvv`` times their lag.

    The cross-correlation of two windows oscillates at about their
    dominant frequency $f_k$, so its other peaks lie about whole periods
    $1/f_k$ from the main one. They stay outside the search when every
    bound is below half a period. The largest ``max_dvv`` that does so is
    ``safe_max_dvv`` of `wcc_arrays()`,

    $$
    \varepsilon_{\text{safe}} = \min_k \frac{1}{2 f_k\, |t_k|},
    $$

    with $f_k$ (Hz, ``window_frequency``) the mean frequency of the power
    spectrum of the reference's tapered window $k$. This is a rule of
    thumb, not a guarantee: a change larger than it can still come out
    with a wrong sign, through a peak a period away that falls inside the
    bound, so check the per-window delays (`wcc_arrays()`); measure large
    changes with `dtw()`, at earlier lags or at lower frequencies.

    With $\tilde r$ and $\tilde u$ the tapered windows $k$ of the reference
    and the current trace,

    $$
    R_k(\tau) = \sum_i \tilde r(t_i)\,\tilde u(t_i + \tau), \qquad
    \delta t_k = \arg\max_\tau R_k(\tau), \qquad
    \delta t_k = a + b\,t_k, \qquad \frac{\mathrm{d}v}{v} = -b,
    $$

    where $\tau$ (s) runs over the whole samples up to
    $\lfloor \beta_k f_s \rfloor + 1$ in size before the refinement ($f_s$ the
    sampling rate), $t_k$ is the window's central lag (s) and the line is
    fitted by least squares through the windows not at the bound;
    ``window_cc`` is $R_k(\delta t_k)/\sqrt{\sum \tilde r^2 \sum \tilde u^2}$,
    clamped to $[-1, 1]$. See
    [About waveform processing](../about/waveform.qmd#method).

    Examples
    --------
    ```python
    import seis.waveform as wf
    from seis import examples

    reference, current = examples.make_dvv_pair(dvv=0.004)
    table = wf.wcc(reference, current, lag_window=(10.0, 60.0), window_length=10.0,
                   max_dvv=0.006)
    print(table["dvv"].round(3).tolist())  # [0.004]
    ```
    """
    params = DVV_DEFAULTS["wcc"].collect(locals(), _NAMES["wcc"])
    return _measure("wcc", reference, current, zero_lag, params)


@cite("snieder2002", "hale2013", "mikesell2015")
def dtw_arrays(
    reference,
    current,
    sampling_rate,
    *,
    start_lag: float = 0.0,
    lag_window: tuple[float, float] | None = None,
    side: str | None = None,
    max_dvv: float | None = None,
    b: int | None = None,
    fit_intercept: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    r"""
    dv/v by dynamic time warping (DTW), on arrays. See `dtw()` for the method
    and the keywords.

    Parameters
    ----------
    reference : numpy.ndarray
        The reference waveform, 1-D float64 (read without a copy).
    current : numpy.ndarray
        The current waveforms, 2-D (one per row; a 1-D array is one row),
        as long as ``reference`` (float64 C-contiguous arrays are read
        without a copy).
    sampling_rate : float
        Samples per second (Hz).
    start_lag : float, default 0.0
        The lag of the first sample (s).
    lag_window : tuple of float
        As for `dtw()`.
    side : str
        As for `dtw()`.
    max_dvv : float
        As for `dtw()`.
    b : int
        As for `dtw()`.
    fit_intercept : bool
        As for `dtw()`.

    Returns
    -------
    dict
        Per current trace: ``dvv``, ``dvv_error``, ``intercept`` (s),
        ``distance`` and ``status`` (`DVV_STATUS`). Per sample of the lag
        window: ``lag`` (s). Per current trace and sample (2-D): ``shift``
        (s, the warping path: positive when the current waveform arrives
        later).

    Raises
    ------
    ValueError
        Invalid parameters or inputs (also a largest shift not shorter than
        the lag window, or more than ``DVV_LIMITS["max_dtw_cells"]``
        samples times shifts). Bad data in a current trace fails that trace
        only (``status``).

    Notes
    -----
    ``dvv`` is $-b$ for the least-squares line $y = a + b\,t$ through each
    sample's ``shift`` $y$ (s) at its ``lag`` $t$ (s), and
    ``intercept`` is $a$; see `dtw()`.
    """
    params = DVV_DEFAULTS["dtw"].collect(locals(), _NAMES["dtw"])
    return _measured(
        "dtw",
        reference,
        current,
        sampling_rate,
        start_lag,
        params,
        _debug_input_addresses,
    )


@cite("snieder2002", "hale2013", "mikesell2015")
def dtw(
    reference,
    current,
    *,
    zero_lag: float | str | None = None,
    lag_window: tuple[float, float] | None = None,
    side: str | None = None,
    max_dvv: float | None = None,
    b: int | None = None,
    fit_intercept: bool | None = None,
) -> pd.DataFrame:
    r"""
    Relative velocity change (dv/v) by dynamic time warping (DTW).

    The warping path is the shift of each sample of the current waveform
    (whole samples, within ``+-L``) that minimizes the summed squared
    difference from the reference, the shift changing by at most one
    sample every ``b`` samples (Hale, 2013; Mikesell et al., 2015); dv/v is
    minus the slope of the shifts against lag (least squares).

    Parameters
    ----------
    reference : obspy.Trace, Patch or Spool
        The reference waveform (see `stretching()`).
    current : obspy.Stream, Patch or Spool
        The current waveforms (see `stretching()`).
    zero_lag : float or str, default 0
        Where zero lag is in every trace (see `stretching()`).
    lag_window : tuple of float
        ``(min_lag, max_lag)`` (s), required (see `stretching()`).
    side : str, default "causal"
        ``"causal"``, ``"acausal"`` or ``"both"`` (see `stretching()`).
    max_dvv : float, default 0.1
        The largest ``|dv/v|`` the path can follow: it sets the largest
        shift, ``L = ceil(max_dvv * t_max * sampling_rate)`` samples for the
        largest lag ``t_max`` of the window.
    b : int, default 1
        The strain limit of Hale (2013): the shift changes by at most one
        sample every ``b`` samples, so the path follows ``|dv/v|`` up to
        ``1 / b``. A larger ``b`` smooths the path; keep it well below
        ``1 / |dv/v|``.
    fit_intercept : bool, default True
        Fit the shifts with an intercept, or through the origin.

    Returns
    -------
    pandas.DataFrame
        One row per current trace (or part between gaps): ``seed_id``,
        ``starttime``, ``patch``, ``dvv``, ``dvv_error`` (the standard error of
        the slope, which treats every sample as independent, but at least one
        sample over the lags of the window: ``1 / (sampling_rate * span)``),
        ``intercept`` (s), ``distance`` (the summed squared difference along
        the path) and ``status`` (`DVV_STATUS`). `dtw_arrays()` also gives
        the warping path.

    Warns
    -----
    DvvFailedWarning
        Current traces not measured, counted by status.

    Notes
    -----
    DTW follows shifts of many periods without cycle skipping, so it suits
    large or lag-dependent changes. The shifts are whole samples, so ``dvv``
    is known to about one sample over the lags of the window at best, 3e-4
    for 100 Hz and 30 s, which is the least ``dvv_error``; a smaller change
    may leave no shift and a ``dvv`` of 0. With noise the real error is
    larger than ``dvv_error``, most of all at the default ``b``: at a signal
    to noise ratio of 3, 7e-3 for ``b=1`` and 1e-3 for ``b=10`` (1 to 4 Hz,
    lags of 10 to 40 s). Shifts the trace cannot provide (at the
    window's ends) take the error of the nearest sample that can, as in
    SeisDvv.jl. Memory grows as the window's samples times ``2 L + 1``.

    With $r_i$ and $u_i$ the reference and current samples at the lags
    $t_i$ (s) of the window, $b$ the strain limit (samples) and
    $|\ell| \le L = \max(1, \lceil \varepsilon_{\max} f_s \max_i |t_i| \rceil)$
    ($\varepsilon_{\max}$ = ``max_dvv``, $f_s$ the sampling rate), the error
    of a shift of $\ell$ samples and the accumulated distance are (Mikesell et
    al., 2015, eqs. 7 and 10, with the traces' roles exchanged so that a
    positive shift is a later current arrival)

    $$
    e(i, \ell) = (r_i - u_{i + \ell})^2, \qquad
    d(i, \ell) = e(i, \ell) + \min\begin{cases}
      d(i - b, \ell - 1) + \sum_{k = i - b + 1}^{i - 1} e(k, \ell - 1), \\
      d(i - 1, \ell), \\
      d(i - b, \ell + 1) + \sum_{k = i - b + 1}^{i - 1} e(k, \ell + 1),
    \end{cases}
    $$

    with $d(0, \ell) = e(0, \ell)$; the path is backtracked from the
    smallest $d$ at the last sample, its shifts $s_i$ (s) are fitted as
    $s_i = a + b' t_i$ by least squares and $\mathrm{d}v/v = -b'$. With
    ``side="both"`` each side has its own path, and both are fitted
    together. See
    [About waveform processing](../about/waveform.qmd#method).

    Examples
    --------
    ```python
    import seis.waveform as wf
    from seis import examples

    reference, current = examples.make_dvv_pair(dvv=0.004)
    table = wf.dtw(reference, current, lag_window=(10.0, 60.0), max_dvv=0.02)
    print(table["dvv"].round(3).tolist())  # [0.004]
    ```
    """
    params = DVV_DEFAULTS["dtw"].collect(locals(), _NAMES["dtw"])
    return _measure("dtw", reference, current, zero_lag, params)


#: The keywords of each method passed to the binding.
_NAMES = {method: tuple(names) for method, names in DVV_DEFAULTS.items()}

__all__ = [
    "DVV_DEFAULTS",
    "DVV_LIMITS",
    "DVV_STATUS",
    "dtw",
    "dtw_arrays",
    "mwcs",
    "mwcs_arrays",
    "stretching",
    "stretching_arrays",
    "wcc",
    "wcc_arrays",
]
