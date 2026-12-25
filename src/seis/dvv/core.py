"""Relative velocity changes (dv/v) by coda wave interferometry, in Rust (the
crate ``seis-dvv``)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pandas as pd

from seis._seis import dvv as _dvv
from seis.citations import cite
from seis.core import _lanes, _warn
from seis.core._checks import in_order, not_negative
from seis.core._params import Defaults, check_settings, compiled_names, takes_settings
from seis.warnings import FitFailedWarning, RiskySettingWarning

#: The parameters of the bindings that are options of the functions.
_OPTIONS = ("lag_window", "side", "max_dvv", "window_length", "freqmin", "freqmax")

SETTINGS = Defaults(
    {
        k: v
        for defaults in _dvv.DEFAULTS.values()
        for k, v in defaults.items()
        if k not in _OPTIONS
    }
)
"""
The ``settings`` of the four functions and their defaults. Give only those that
you change. Their docstrings say what each one does.
"""

#: The settings of each method.
_OF_METHOD = {
    method: SETTINGS.part(k for k in defaults if k not in _OPTIONS)
    for method, defaults in _dvv.DEFAULTS.items()
}

STATUS = MappingProxyType(dict(_dvv.STATUS))
"""What the ``status`` of a row means (0: measured)."""

#: The status of a waveform whose samples aren't at the lags of the reference's.
_MISMATCH = 6

#: The columns of each method after ``seed_id``, ``time_min`` and ``patch``.
_COLUMNS = {
    "stretching": ("dvv", "dvv_uncertainty", "cc", "status"),
    "mwcs": ("dvv", "dvv_uncertainty", "intercept", "coherence", "n_windows", "status"),
    "wcc": ("dvv", "dvv_uncertainty", "intercept", "cc", "n_windows", "status"),
    "dtw": ("dvv", "dvv_uncertainty", "intercept", "misfit", "status"),
}

#: The options of the binding that have other names here.
_names = compiled_names(
    freqmin="frequency_min",
    freqmax="frequency_max",
    lag_window=("lag_min", "lag_max"),
)


def _stations(lanes, lags: bool) -> list[tuple[str, ...]]:
    """The network and station codes of the source, which correlations by
    ``seed_id`` name, and of the channel of each lane; "" where not named."""
    sources = lanes.coordinate("source_seed_id") if lags else [""] * len(lanes)
    own = zip(lanes.network, lanes.station, strict=True)
    return [
        (*f"{source or ''}..".split(".")[:2], *of)
        for source, of in zip(sources, own, strict=True)
    ]


def _check_pair(one, lanes, lags: bool) -> None:
    """``ValueError`` for a waveform of other stations than the reference: a
    code that both name differs."""
    (first,) = _stations(one, lags)
    for k, other in enumerate(_stations(lanes, lags)):
        if any(a and b and a != b for a, b in zip(first, other, strict=True)):
            of, wanted = (
                " with ".join(".".join(p) for p in (c[:2], c[2:]) if any(p))
                for c in (other, first)
            )
            raise ValueError(
                f"current: waveform {k} is of {of}, but reference is of {wanted}; "
                "select those of the same stations, the same one as the source"
            )


def _measure(
    method, reference, current, window, zero_lag, settings, **options
) -> pd.DataFrame:
    """The table of ``method``, a function of the binding."""
    params = options | check_settings(settings, _OF_METHOD[method])
    low, high = in_order("lag", *window)
    params["lag_window"] = not_negative("lag_min", low), high
    _dvv.check_params(method, **params)
    one = _lanes.lanes(reference, lags=True)
    lanes = _lanes.given_lanes(current, lags=True)
    if len(one) != 1:
        raise ValueError(
            f"reference: must be one channel without gaps, got {len(one)} records"
        )
    lags, rate, npts = bool(one.lag[0]), float(one.rate[0]), int(one.npts[0])
    if (lanes.lag != lags).any():
        raise ValueError(
            "current: must have lags or dates for its samples as reference has"
        )
    if lags != (zero_lag is None):
        raise ValueError(
            "zero_lag: must not be given, as the waveforms are at lags"
            if lags
            else "zero_lag: must be given for waveforms with dates, the time of zero "
            "lag after the first sample (s)"
        )
    _check_pair(one, lanes, lags)
    trace, zero = one.data[0], zero_lag
    if np.isnan(trace).all():
        raise ValueError(
            "reference: all its samples are NaN, as in the stack of a pair that no "
            "window holds; put the channels into one patch before correlate(), as "
            "windows.concatenate(seed_id=None) does"
        )
    if lags:
        # (labels are whole nanoseconds: zero lag that is so near a sample, or
        # halfway between two, is there)
        zero = -one.start[0] * rate / 1e9 * one.speed[0]
        on = round(2 * zero) / 2
        zero = (on if abs(zero - on) <= rate / 1e9 else zero) / rate
    elif not np.isfinite(zero):
        raise ValueError(f"zero_lag: must be finite, got {zero}")
    elif params["side"] in (None, "both"):  # (a coda is after its origin)
        params["side"] = "causal"
    # (zero lag must be at the same sample, to a hundredth of one)
    first, start = (x.start * x.rate * x.speed for x in (one, lanes))
    match = _lanes.same_rate(lanes.rate, rate) & (lanes.npts == npts)
    match &= ~lanes.lag | (np.abs(start - first) <= 1e7)
    if len(lanes) and not match.any():
        raise ValueError(
            f"current: none of its {len(lanes)} waveforms has the {npts} samples of "
            f"reference, at {rate:g} Hz and the same lags"
        )
    data = np.reshape(lanes.take(match).data, (match.sum(), npts))
    out = getattr(_dvv, method)(trace, data, rate, -float(zero), **params)
    if method == "wcc" and options["max_dvv"] > out["safe_max_dvv"]:
        safe = 0.995 * out["safe_max_dvv"]  # (no larger when rounded to 3 digits)
        _warn.warn(
            RiskySettingWarning,
            f"max_dvv={options['max_dvv']:g} lets a window take the correlation peak "
            f"of another period (cycle skipping); max_dvv={safe:.3g} keeps the search "
            "of each within half a period",
        )
    # (a waveform is no measurement of itself, however well it fits)
    error = out.pop("dvv_error")
    out["dvv_uncertainty"] = np.where((data == trace).all(1), np.nan, error)
    if method == "dtw":
        out["misfit"] = out.pop("distance")
    start = lanes.start.view("datetime64[ns]")
    if lags:  # (the dates that were correlated)
        dates = pd.to_datetime(pd.Series(lanes.coordinate("time_min")))
        start = dates.to_numpy("M8[ns]")
    table = pd.DataFrame(
        {
            "seed_id": pd.array(lanes.ids, dtype="str"),
            "time_min": start,
            "patch": lanes.patch,
        }
    )
    for name in _COLUMNS[method]:
        fill = {"status": _MISMATCH, "n_windows": 0}.get(name, np.nan)
        table[name] = np.full(len(lanes), fill, dtype=out[name].dtype)
        table.loc[match, name] = out[name]
    failed = table["status"][table["status"] != 0]
    if len(failed) < len(table):  # (some have too few windows, or no correlation)
        failed = failed[~failed.isin([3, 5])]
    if len(failed):
        reasons = "; ".join(
            f"{n} {STATUS[code]}" for code, n in failed.value_counts(sort=False).items()
        )
        _warn.warn(
            FitFailedWarning,
            f"{len(failed)} of {len(table)} current trace(s) without a {method} dv/v: "
            f"{reasons}",
        )
    return table


@cite("snieder2002", "lobkis2003", "sensschonfelder2006", "weaver2011")
@_names
@takes_settings(_OF_METHOD["stretching"])
def stretching(
    reference,
    current,
    *,
    lag_min: float,
    lag_max: float,
    frequency_min: float,
    frequency_max: float,
    zero_lag: float | None = None,
    side: str = "both",
    max_dvv: float = 0.1,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    dv/v by stretching the lag axis of each current waveform until it fits the
    reference best.

    It does not filter: give waveforms that are in the band already, as
    `seis.Patch.pass_filter()` makes them. ``frequency_min`` and ``frequency_max``
    only say which band that is, for ``dvv_uncertainty`` and for the steps of the
    search.

    Parameters
    ----------
    reference : Patch, Spool or anything `seis.spool()` reads
        The reference, one channel without gaps, such as the stack of all
        correlations or the coda of the first of several repeating earthquakes,
        filtered to ``frequency_min`` to ``frequency_max``.
    current : Patch, Spool or anything `seis.spool()` reads
        The waveforms to compare with it, filtered likewise, as many samples at
        the same rate and lags, and of the same stations: others are an error.
    lag_min, lag_max : float
        The smallest and the largest lag to use (s), such as 10 and 60: the coda
        after the direct waves and before the noise.
    frequency_min, frequency_max : float
        The band that the waveforms were filtered to (Hz). Nothing is filtered to it.
    zero_lag : float, optional
        For waveforms with dates, such as records of earthquakes: the time of
        zero lag, the origin, after the first sample of each (s). Correlations
        say it themselves.
    side : str, default "both"
        ``"both"`` for every side of zero lag that correlations have, and for the
        positive lags of waveforms with dates, a coda. ``"causal"`` for the positive
        lags alone, ``"acausal"`` for the negative ones. Name the stronger side where
        the other holds little but noise.
    max_dvv : float, default 0.1
        The largest change to look for, as a fraction.
    settings : dict, optional
        The rarely used parameter:

        - ``n_stretch``, default None: Stretches tried from ``-max_dvv`` to
          ``max_dvv`` before the best one is refined; None: as many as the band and
          the lags need.

    Returns
    -------
    pandas.DataFrame
        A row for each current waveform, in order: ``seed_id``, ``time_min``
        (that of the records for correlations), ``patch`` (its place in
        ``current``), ``dvv`` (a fraction, positive for faster waves),
        ``dvv_uncertainty`` (about one standard deviation, missing for the reference
        itself), ``cc`` (the correlation with the reference at that change) and
        ``status``.
        Where the status isn't 0 nothing was measured, for the reason in
        `STATUS`. A warning counts such rows, but those with too few windows or no
        positive correlation only if no row was measured. A waveform of noise alone
        mostly has status 0 too, at a low ``cc``.

    Examples
    --------
    ```python
    from seis import dvv, examples

    reference, current = examples.make_dvv_pair(dvv=0.004)
    change = dvv.stretching(
        reference,
        current,
        lag_min=10.0,
        lag_max=60.0,
        frequency_min=0.5,
        frequency_max=2.0,
    )
    ```

    More in the [guide](../user-guide/dvv.qmd).
    """
    window = lag_min, lag_max
    options = dict(
        side=side, max_dvv=max_dvv, freqmin=frequency_min, freqmax=frequency_max
    )
    return _measure(
        "stretching", reference, current, window, zero_lag, settings, **options
    )


@cite("snieder2002", "poupinet1984", "clarke2011", "lecocq2014")
@_names
@takes_settings(_OF_METHOD["mwcs"])
def mwcs(
    reference,
    current,
    *,
    lag_min: float,
    lag_max: float,
    window_length: float,
    frequency_min: float,
    frequency_max: float,
    zero_lag: float | None = None,
    side: str = "both",
    max_dvv: float = 0.1,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    dv/v by the moving-window cross-spectrum: the slope of the delays of many
    windows along the coda, each from the phases of its cross-spectrum.

    Parameters
    ----------
    reference, current : Patch, Spool or anything `seis.spool()` reads
        The waveforms, as for `stretching()`.
    lag_min, lag_max : float
        The smallest and the largest lag to use (s).
    window_length : float
        Length of a window (s): several periods of ``frequency_min``.
    frequency_min, frequency_max : float
        The band whose phases are used (Hz).
    zero_lag : float, optional
        For waveforms with dates (s), as for `stretching()`.
    side : str, default "both"
        ``"both"``, ``"causal"`` or ``"acausal"``, as for `stretching()`.
    max_dvv : float, default 0.1
        Windows whose delay is a larger fraction of their lag are not used.
    settings : dict, optional
        The rarely used parameters, only those you change:

        - ``window_step``, default None: From one window to the next (s); None: half
          of ``window_length``.
        - ``smoothing_half_window``, default 5: The spectra are smoothed over this
          many frequencies to each side.
        - ``min_coherence``, default 0.65: Windows of a lower mean coherence are not
          used.
        - ``max_delay_error``, default 0.1: Windows whose delay has a larger error
          (s) are not used.
        - ``fit_intercept``, default True: Whether all lags may have a delay in
          common (``intercept``); False: the line goes through zero lag.

    Returns
    -------
    pandas.DataFrame
        The table of `stretching()`, with ``intercept`` (s), a delay that all lags
        have in common, ``coherence``, the mean of the windows used, and
        ``n_windows``, their number, in place of ``cc``.

    Examples
    --------
    ```python
    from seis import dvv, examples

    reference, current = examples.make_dvv_pair(dvv=0.004)
    change = dvv.mwcs(
        reference, current, lag_min=10.0, lag_max=60.0, window_length=10.0,
        frequency_min=0.5, frequency_max=2.0,
    )
    ```

    More in the [guide](../user-guide/dvv.qmd).
    """
    window = lag_min, lag_max
    options = dict(
        side=side, max_dvv=max_dvv, freqmin=frequency_min, freqmax=frequency_max
    )
    options["window_length"] = window_length
    return _measure("mwcs", reference, current, window, zero_lag, settings, **options)


@cite("snieder2002", "mikesell2015", "cespedes1995")
@_names
@takes_settings(_OF_METHOD["wcc"])
def wcc(
    reference,
    current,
    *,
    lag_min: float,
    lag_max: float,
    window_length: float,
    max_dvv: float,
    zero_lag: float | None = None,
    side: str = "both",
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    dv/v by windowed cross-correlation: the slope of the delays of many windows
    along the coda, each from the highest peak of its correlation.

    Parameters
    ----------
    reference, current : Patch, Spool or anything `seis.spool()` reads
        The waveforms, as for `stretching()`.
    lag_min, lag_max : float
        The smallest and the largest lag to use (s).
    window_length : float
        Length of a window (s).
    max_dvv : float
        The largest change to look for, such as 0.01: the delay of a window is
        searched up to this fraction of its lag. Where that is more than half a
        period, a window can take the peak of another one; a warning then names
        the largest value that is safe.
    zero_lag : float, optional
        For waveforms with dates (s), as for `stretching()`.
    side : str, default "both"
        ``"both"``, ``"causal"`` or ``"acausal"``, as for `stretching()`.
    settings : dict, optional
        The rarely used parameters, only those you change:

        - ``window_step``, default None: From one window to the next (s); None: half
          of ``window_length``.
        - ``fit_intercept``, default True: Whether all lags may have a delay in
          common (``intercept``); False: the line goes through zero lag.

    Returns
    -------
    pandas.DataFrame
        The table of `stretching()`, with ``intercept`` (s), a delay that all lags
        have in common, ``cc``, the mean of the windows used, and ``n_windows``,
        their number. The scatter is up to twice ``dvv_uncertainty``.

    Examples
    --------
    ```python
    from seis import dvv, examples

    reference, current = examples.make_dvv_pair(dvv=0.004)
    change = dvv.wcc(
        reference, current, lag_min=10.0, lag_max=60.0, window_length=10.0,
        max_dvv=0.006,
    )
    ```

    More in the [guide](../user-guide/dvv.qmd).
    """
    window = lag_min, lag_max
    options = dict(side=side, max_dvv=max_dvv, window_length=window_length)
    return _measure("wcc", reference, current, window, zero_lag, settings, **options)


@cite("snieder2002", "hale2013", "mikesell2015")
@_names
@takes_settings(_OF_METHOD["dtw"])
def dtw(
    reference,
    current,
    *,
    lag_min: float,
    lag_max: float,
    zero_lag: float | None = None,
    side: str = "both",
    max_dvv: float = 0.1,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    dv/v by dynamic time warping: the slope of the shifts, one for each sample,
    that make the current waveform most like the reference.

    Parameters
    ----------
    reference, current : Patch, Spool or anything `seis.spool()` reads
        The waveforms, as for `stretching()`.
    lag_min, lag_max : float
        The smallest and the largest lag to use (s).
    zero_lag : float, optional
        For waveforms with dates (s), as for `stretching()`.
    side : str, default "both"
        ``"both"``, ``"causal"`` or ``"acausal"``, as for `stretching()`.
    max_dvv : float, default 0.1
        The largest change to look for: shifts go up to this fraction of the
        largest lag. At most ``1 / b``, as they can't follow a larger change.
    settings : dict, optional
        The rarely used parameters, only those you change. For very noisy waveforms
        ``{"b": 50}``, with a ``max_dvv`` of 0.02:

        - ``fit_intercept``, default True: Whether all lags may have a delay in
          common (``intercept``); False: the line goes through zero lag.
        - ``b``, default 10: The shift changes by one sample at most in this many
          samples: more is smoother. ``max_dvv`` can't be larger than ``1 / b``, as
          the shifts can't follow such a change.

    Returns
    -------
    pandas.DataFrame
        The table of `stretching()`, with ``intercept`` (s), a shift that all lags
        have in common, and ``misfit``, the sum of the squared differences that
        are left, in place of ``cc``. Shifts are whole samples, so
        ``dvv_uncertainty`` is at least one sample over the lags compared, and often
        that in every row: too much for clean waveforms, and too little for very
        noisy ones.

    Examples
    --------
    ```python
    from seis import dvv, examples

    reference, current = examples.make_dvv_pair(dvv=0.004)
    change = dvv.dtw(reference, current, lag_min=10.0, lag_max=60.0, max_dvv=0.02)
    ```

    More in the [guide](../user-guide/dvv.qmd).
    """
    window = lag_min, lag_max
    options = dict(side=side, max_dvv=max_dvv)
    return _measure("dtw", reference, current, window, zero_lag, settings, **options)
