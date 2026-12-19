"""Characteristic functions, triggers and pickers on ObsPy streams and arrays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from obspy import Stream, Trace

from seis._seis import pick as _pick
from seis.citations import cite
from seis.citations._bib import OBSPY
from seis.core import tables as T
from seis.core import warnings as aw
from seis.core._checks import require_columns
from seis.core._params import Defaults, reject_unknown
from seis.core._traces import array_rows, split_traces
from seis.core._traces import rates as _rates
from seis.core.times import to_datetime64
from seis.pick import _catalog as C
from seis.pick._warnings import (
    PickSkippedWarning,
    PickUncertaintyWarning,
    StationSkippedWarning,
)
from seis.waveform import Stream as SeisStream
from seis.waveform import Trace as SeisTrace
from seis.waveform._core import _derive

DEFAULTS = Defaults(_pick.DEFAULTS)
"""
Defaults of the parameters left ``None``, from the Rust binding, by
method: ``"classic"``, ``"recursive"``, ``"delayed"``, ``"carl"``,
``"z"`` and ``"filterpicker"`` (their parameters and trigger thresholds
``on`` and ``off``), ``"baer"``, ``"ar_aic"``, ``"refine"``,
``"trigger"`` (``max_length`` in seconds, ``None`` for no limit, and
``delete_long``), ``"phases"``, the phase hint by component, and
``"polarity"`` (the keywords of `polarity()`).
"""

METHODS = tuple(_pick.METHODS)
"""Methods of `characteristic()` and `trigger()`."""

POLARITY_METHODS = tuple(_pick.POLARITY_METHODS)
"""Methods of `polarity()`: ``"pugh"`` and ``"sign"``."""

POLARITY_STATUS = MappingProxyType(dict(_pick.POLARITY_STATUS))
"""
Codes of the ``status`` of `polarity_arrays()` (0: measured) and their
meanings.
"""

POLARITY_COMMENT = C.COMMENT_PREFIX
"""
Start of the pick comment in which `polarity()` stores the probabilities
of a catalog's picks: ``"seis.pick.polarity pugh: p_up=0.981234
p_down=0.018766"``.
"""

EXTRA_COLUMNS = ("strength", "end_time", "period")
"""
Columns of the pick tables after the pick schema of `seis.core._schema`
(``event_id`` left out): ``strength`` (the method's measure of the pick,
see each function), ``end_time`` (the trigger's end; NaT for pickers)
and ``period`` (s, FilterPicker's trigger band; NaN otherwise).
"""

_POLARITY = {1: "positive", -1: "negative", 0: "undecidable"}


# ------------------------------------------------------------------ inputs


def _method_params(
    method: str, params: Mapping[str, Any], function: str
) -> dict[str, Any]:
    """The given parameters of ``method`` (``TypeError`` for others, naming
    those the method takes)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; use one of {list(METHODS)}")
    known = set(DEFAULTS[method]) - {"on", "off"}
    hint = f"method {method!r} takes {sorted(known)}"
    reject_unknown(
        function,
        {k: v for k, v in params.items() if k not in known},
        dict.fromkeys(params, hint),
    )
    return {k: v for k, v in params.items() if v is not None}


def _given(section: str, params: Mapping[str, Any], function: str) -> dict[str, Any]:
    """The parameters of ``DEFAULTS[section]`` that are not None
    (``TypeError`` for others)."""
    unknown = {k: v for k, v in params.items() if k not in DEFAULTS[section]}
    # ObsPy's order of the words (lta_p), which reads as seconds in lta_s
    swapped = {k: "_".join(reversed(k.split("_"))) for k in unknown}
    replaced = {k: f"use {v}" for k, v in swapped.items() if v in DEFAULTS[section]}
    reject_unknown(function, unknown, replaced)
    return DEFAULTS[section].collect(params, params)


def _array_traces(data) -> list[np.ndarray]:
    """A 1-D array, the rows of a 2-D array, or a sequence of 1-D arrays, as
    float64 arrays (not copied when already float64)."""
    return [np.asarray(r, dtype=np.float64) for r in array_rows(data)]


def _data(tr: Trace) -> np.ndarray:
    """A trace's samples as float64 (not copied when already float64)."""
    return np.ascontiguousarray(tr.data, dtype=np.float64)


def _phased(traces: list[Trace], phases: Mapping[str, str | None] | None):
    """The traces whose component (last letter of the channel code) is in
    the rule, with the phase hint ("" for a component mapped to None or "",
    which is picked without a hint)."""
    rule = DEFAULTS["phases"] if phases is None else phases
    rule = {str(k).upper(): "" if v is None else str(v) for k, v in rule.items()}
    out = []
    for tr in traces:
        hint = rule.get(tr.stats.channel[-1:].upper())
        if hint is not None:
            out.append((tr, hint))
    return out


# ----------------------------------------------------------------- outputs


def _times(traces: list[Trace], trace: np.ndarray, index: np.ndarray) -> np.ndarray:
    """``datetime64[ns]`` of samples ``index`` of traces ``trace``."""
    start = np.array([tr.stats.starttime.ns for tr in traces], dtype=np.int64)
    rate = np.array([tr.stats.sampling_rate for tr in traces], dtype=np.float64)
    trace = np.asarray(trace, dtype=np.int64)
    if not len(trace):
        return np.array([], dtype="datetime64[ns]")
    offset = np.round(np.asarray(index, dtype=np.float64) * (1e9 / rate[trace]))
    return (start[trace] + offset.astype(np.int64)).astype("datetime64[ns]")


def _table(
    method: str,
    traces: list[Trace],
    trace: np.ndarray,
    index: np.ndarray,
    phase_hint,
    *,
    uncertainty=None,
    polarity=None,
    onset=None,
    strength=None,
    end_index=None,
    period=None,
) -> pd.DataFrame:
    """The pick table of picks at samples ``index`` of traces ``trace``."""
    n = len(trace)
    nan = np.full(n, np.nan)

    def codes(attr: str) -> list[str]:
        return [getattr(traces[i].stats, attr) for i in trace]

    df = T.new_rows(
        "picks",
        "pick",
        time=_times(traces, trace, index),
        network=codes("network"),
        station=codes("station"),
        location=codes("location"),
        channel=codes("channel"),
        phase_hint=list(phase_hint)
        if not isinstance(phase_hint, str)
        else [phase_hint] * n,
        polarity=[None] * n if polarity is None else list(polarity),
        onset=[None] * n if onset is None else list(onset),
        uncertainty=nan
        if uncertainty is None
        else np.asarray(uncertainty, dtype=float),
        evaluation_mode=["automatic"] * n,
        evaluation_status=["preliminary"] * n,
        method_id=[f"smi:local/seis/method/pick/{method}"] * n,
    ).drop(columns="event_id")
    df["strength"] = nan if strength is None else np.asarray(strength, dtype=float)
    df["end_time"] = (
        np.full(n, np.datetime64("NaT", "ns"))
        if end_index is None
        else _times(traces, trace, end_index)
    )
    df["period"] = nan if period is None else np.asarray(period, dtype=float)
    return df.sort_values("time", kind="stable", ignore_index=True)


def empty_picks() -> pd.DataFrame:
    """An empty pick table with the columns of every pick table here."""
    return _table("none", [], np.array([], dtype=np.int64), np.array([]), [])


# --------------------------------------------------------- characteristic


def _parts(tr: Trace) -> list[np.ndarray]:
    """
    The samples of a trace between its gaps (masked samples) as float64,
    as ``Trace.split()`` cuts it; only those samples are converted, and a
    fully masked trace gives one empty part (so that its parameters are
    checked as those of an empty trace).
    """
    if not np.ma.is_masked(tr.data):
        return [_data(tr)]
    runs = np.ma.flatnotmasked_contiguous(tr.data) or [slice(0, 0)]
    raw = np.ma.getdata(tr.data)
    return [np.ascontiguousarray(raw[r], dtype=np.float64) for r in runs]


def _functions(traces: list[Trace], method: str, kw: dict) -> list[np.ndarray]:
    """
    The characteristic function of each trace, computed in parallel on
    the samples between its gaps (each part on its own, as on the traces of
    ``Trace.split()``, at the trace's sampling rate); a trace with gaps
    gives a masked array with the same mask, whose masked samples hold NaN
    (below every trigger threshold).
    """
    parts = [_parts(tr) for tr in traces]
    rates = [
        tr.stats.sampling_rate for tr, p in zip(traces, parts, strict=True) for _ in p
    ]
    flat = [x for p in parts for x in p]
    cfs = iter(
        _pick.characteristic(flat, np.array(rates, dtype=np.float64), method, **kw)
    )
    out = []
    for tr, p in zip(traces, parts, strict=True):
        if not np.ma.is_masked(tr.data):
            out.append(next(cfs))
            continue
        mask = np.ma.getmaskarray(tr.data).copy()
        full = np.full(len(mask), np.nan)
        full[~mask] = np.concatenate([next(cfs) for _ in p])
        out.append(np.ma.masked_array(full, mask=mask))
    return out


@cite("allen1978", "withers1998", "johnson1995", "lomax2012", *OBSPY)
def characteristic(stream, method: str = "recursive", **params):
    r"""
    Characteristic functions of a stream or trace.

    Parameters
    ----------
    stream : obspy.Stream or obspy.Trace
        An ObsPy Stream or Trace. A trace with gaps (masked samples) is
        computed on the samples between them, each part on its own, as on
        the traces of ``Trace.split()``.
    method : str, default "recursive"
        ``"classic"`` (Allen, 1978), ``"recursive"`` (Withers et al.,
        1998), ``"delayed"`` (delayed STA/LTA), ``"carl"`` (Earthworm's
        carlSTAtrig), ``"z"`` (Z-detector) or ``"filterpicker"`` (the
        summary function of Lomax et al., 2012).
    **params
        The method's parameters, in seconds where they are windows; see
        ``DEFAULTS[method]`` (``on`` and ``off`` are for `trigger()`).

    Returns
    -------
    seis.Stream or seis.Trace
        Of the kind of ``stream`` (a seis one for any ObsPy input): a new
        trace for each trace, with a copy of its stats, whose data are its
        function (float64), with the gaps of a trace with gaps kept as
        masked samples, which hold NaN, so that `trigger_onset_arrays()`
        of the data ends triggers there (a fully masked trace gives a fully
        masked trace). The parts are computed at the trace's sampling rate,
        which the traces of ``Trace.split()`` can carry rounded in the last
        digit (93 Hz as 92.99999999999999).
        `characteristic_arrays()` takes and returns numpy arrays.

    Notes
    -----
    With samples $u_i$ and windows of $n_s$ (``sta``) and $n_l$ (``lta``)
    samples, the STA/LTA functions are ratios of mean squared amplitudes.
    ``"classic"``: both windows end at sample $i$,

    $$
    c_i = \frac{\frac{1}{n_s}\sum_{j=i-n_s+1}^{i} u_j^2}
    {\frac{1}{n_l}\sum_{j=i-n_l+1}^{i} u_j^2},
    $$

    0 for $i < n_l - 1$. ``"recursive"``: $s_i = u_i^2/n_s + (1 - 1/n_s)\,s_{i-1}$,
    $l_i = u_i^2/n_l + (1 - 1/n_l)\,l_{i-1}$ from $s_0 = l_0 = 0$, and
    $c_i = s_i/l_i$, 0 for $i < n_l$. ``"delayed"``: as ``"classic"`` with
    the long window ending at sample $i - n_s - 1$, 0 for
    $i < n_s + n_l + 50$. ``"z"``: the sum of $u_j^2$ over the $n_s$ samples
    before $i$, minus its mean over the trace and divided by its standard
    deviation. ``"carl"`` and ``"filterpicker"`` are written out, with the
    others, in the [About the pickers](../about/pick.qmd) note.

    Examples
    --------
    ```python
    import seis
    from seis import pick

    st = seis.read()  # ObsPy's example stream
    cf = pick.characteristic(st, "classic", sta=0.5, lta=10.0)
    cf_z = pick.characteristic(st.select(component="Z")[0], "classic")
    ```
    """
    if not isinstance(stream, Stream | Trace):
        raise TypeError(
            "characteristic takes an obspy Stream or Trace, not "
            f"{type(stream).__name__}; use characteristic_arrays for numpy arrays"
        )
    kw = _method_params(method, params, "characteristic")
    traces = [stream] if isinstance(stream, Trace) else list(stream)
    out = [
        SeisTrace(data=cf, header=tr.stats.copy())
        for tr, cf in zip(traces, _functions(traces, method, kw), strict=True)
    ]
    return out[0] if isinstance(stream, Trace) else SeisStream(out)


@cite("allen1978", "withers1998", "johnson1995", "lomax2012", *OBSPY)
def characteristic_arrays(data, sampling_rate, method: str = "recursive", **params):
    """
    Characteristic functions of arrays (see `characteristic()`).

    Parameters
    ----------
    data : numpy.ndarray or sequence of numpy.ndarray
        A numpy array (1-D, or 2-D with one trace per row) or a sequence of
        1-D arrays.
    sampling_rate : float or array_like
        Samples per second, one, or one per trace.
    method : str, default "recursive"
        One of `METHODS` (see `characteristic()`).
    **params
        The method's parameters, in seconds where they are windows; see
        ``DEFAULTS[method]`` (``on`` and ``off`` are for `trigger()`).

    Returns
    -------
    numpy.ndarray or list of numpy.ndarray
        The functions (float64) in the form of ``data``: an array of the
        same shape (the rows of a 2-D array computed in parallel), or a
        list of arrays for a sequence. A function is a signal, not a table,
        so it keeps the form `trigger_onset_arrays()` takes.

    Examples
    --------
    ```python
    import numpy as np

    from seis import pick

    x = np.random.default_rng(0).normal(size=6000)
    cf = pick.characteristic_arrays(x, 100.0, "recursive", sta=0.5, lta=10.0)
    ```
    """
    kw = _method_params(method, params, "characteristic_arrays")
    arrays = _array_traces(data)
    rates = _rates(sampling_rate, len(arrays))
    if isinstance(data, np.ndarray):
        out = _pick.characteristic(arrays, rates, method, stack=True, **kw)
        return out[0] if data.ndim == 1 else out.reshape(data.shape)
    return list(_pick.characteristic(arrays, rates, method, **kw))


# ----------------------------------------------------------------- trigger


@cite("allen1978", "withers1998", "johnson1995", "lomax2012", *OBSPY)
def trigger_arrays(
    data,
    sampling_rate,
    method: str = "recursive",
    *,
    on: float | None = None,
    off: float | None = None,
    max_length: float | None = None,
    delete_long: bool | None = None,
    **params,
) -> dict[str, np.ndarray]:
    """
    Triggers of a characteristic function of arrays (see `trigger()`).

    Parameters
    ----------
    data : numpy.ndarray or sequence of numpy.ndarray
        A numpy array (1-D, or 2-D with one trace per row) or a sequence of
        1-D arrays.
    sampling_rate : float or array_like
        Samples per second, one, or one per trace.
    method : str, default "recursive"
        The characteristic function, one of `METHODS` (see
        `characteristic()`).
    on : float, optional
        Threshold at which a trigger switches on; ``None`` takes
        ``DEFAULTS[method]``.
    off : float, optional
        Threshold below which a trigger switches off (``off <= on``); ``None``
        takes ``DEFAULTS[method]``.
    max_length : float, optional
        Longest trigger (s); see `trigger()`. ``None``: no limit.
    delete_long : bool, optional
        Drop triggers longer than ``max_length`` instead of ending them there
        (``None`` takes ``DEFAULTS["trigger"]``).
    **params
        The method's parameters, in seconds where they are windows; see
        ``DEFAULTS[method]``.

    Returns
    -------
    dict of numpy.ndarray
        One entry per trigger: ``trace`` (the row or sequence position),
        ``index`` (first sample at or above ``on``), ``end_index`` (last
        sample before the function falls below ``off``), all int64, and
        ``strength`` (the function's maximum between them).
        `pandas.DataFrame()` of it gives a table.
    """
    kw = _method_params(method, params, "trigger_arrays")
    kw.update(
        _given(
            "trigger",
            {"max_length": max_length, "delete_long": delete_long},
            "trigger_arrays",
        )
    )
    arrays = _array_traces(data)
    r = _pick.trigger(
        arrays, _rates(sampling_rate, len(arrays)), method, on=on, off=off, **kw
    )
    return _trigger_dict(r)


def _trigger_dict(r) -> dict[str, np.ndarray]:
    """The binding's trigger columns under the names of `trigger_arrays()`."""
    return {
        "trace": r["trace"],
        "index": r["on"],
        "end_index": r["off"],
        "strength": r["strength"],
    }


@cite("allen1978", "withers1998", "johnson1995", "lomax2012", *OBSPY)
def trigger(
    stream,
    method: str = "recursive",
    *,
    on: float | None = None,
    off: float | None = None,
    max_length: float | None = None,
    delete_long: bool | None = None,
    phases: Mapping[str, str | None] | None = None,
    **params,
) -> pd.DataFrame:
    """
    Trigger onsets of a characteristic function as picks.

    A trigger switches on at the first sample where the function reaches
    ``on`` and off at the last sample before it falls below ``off`` (ObsPy's
    ``trigger_onset``). Each trigger is a pick at its first sample.

    Parameters
    ----------
    stream : obspy.Stream, obspy.Trace or sequence of obspy.Trace
        An ObsPy Stream, Trace or sequence of traces. Gaps (masked samples)
        split traces.
    method : str, default "recursive"
        One of `METHODS` (see `characteristic()`).
    on, off
        Thresholds (``off <= on``); ``None`` takes ``DEFAULTS[method]``.
    max_length
        Longest trigger (s); a longer one ends after ``max_length`` (a new
        one can start where the function is above ``on`` again), or with
        ``delete_long`` is dropped. ``None``: no limit.
    delete_long
        Drop triggers longer than ``max_length`` instead of ending them
        there (``None`` takes ``DEFAULTS["trigger"]``).
    phases
        Phase hint by component, the last letter of the channel code
        (default ``DEFAULTS["phases"]``: ``{"Z": "P"}``, so only vertical
        components are picked, as P). Traces of other components are not
        picked; ``{"Z": "P", "N": "S", "E": "S"}`` also picks horizontals
        as S, though a trigger cannot tell P from S: P arrivals on the
        horizontals then come out as S too. A component mapped to ``None``
        (or ``""``) is picked with an empty ``phase_hint``, for triggers
        that are not phases: ``{"Z": None}``.
    **params
        The method's parameters (``DEFAULTS[method]``).

    Returns
    -------
    pandas.DataFrame
        A pick table (`EXTRA_COLUMNS`): ``strength`` is the function's
        maximum during the trigger, ``end_time`` its last sample. Times
        are on the trace's sample grid: sample ``(time - starttime) *
        sampling_rate``. For sample indices without a table, use
        `characteristic()` and `trigger_onset_arrays()`.
    """
    kw = _method_params(method, params, "trigger")
    kw.update(
        _given(
            "trigger", {"max_length": max_length, "delete_long": delete_long}, "trigger"
        )
    )
    picked = _phased(split_traces(stream), phases)
    traces = [tr for tr, _ in picked]
    r = _pick.trigger(
        [_data(tr) for tr in traces],
        np.array([tr.stats.sampling_rate for tr in traces], dtype=np.float64),
        method,
        on=on,
        off=off,
        **kw,
    )
    hints = [picked[i][1] for i in r["trace"]]
    return _table(
        method,
        traces,
        r["trace"],
        r["on"],
        hints,
        strength=r["strength"],
        end_index=r["off"],
    )


@cite(*OBSPY)
def trigger_onset_arrays(
    cf,
    sampling_rate,
    *,
    on: float,
    off: float,
    max_length: float | None = None,
    delete_long: bool | None = None,
) -> dict[str, np.ndarray]:
    """
    Triggers of characteristic functions already computed.

    The trigger logic of `trigger()` and ObsPy's
    `obspy.signal.trigger.trigger_onset()`, without computing the function
    again or building a pick table: a trigger switches on at the first
    sample where ``cf`` reaches ``on`` and off at the last sample before it
    falls below ``off``. NaN is below both thresholds.

    Parameters
    ----------
    cf : numpy.ndarray or sequence of numpy.ndarray
        The functions: a 1-D array, a 2-D array with one function per row,
        or a sequence of 1-D arrays, such as `characteristic_arrays()`
        returns.
        Contiguous float64 rows are not copied; other rows are copied as
        float64. Thresholds are compared in float64, so a float32 sample
        equal to a threshold in float32 (where ObsPy compares) can fall
        just below it here.
    sampling_rate : float or array_like
        Samples per second, one, or one per function; it converts
        ``max_length`` to samples.
    on : float
        Threshold at which a trigger switches on.
    off : float
        Threshold below which a trigger switches off (``off <= on``).
    max_length : float, optional
        Longest trigger (s); a longer one ends after ``max_length``, or with
        ``delete_long`` is dropped. ``None``: no limit. ObsPy's ``max_len``
        is in samples: ``max_length = max_len / sampling_rate``.
    delete_long : bool, optional
        Drop triggers longer than ``max_length`` instead of ending them
        there (``None`` takes ``DEFAULTS["trigger"]``; ObsPy's
        ``max_len_delete``).

    Returns
    -------
    dict of numpy.ndarray
        One entry per trigger, in order of function and time: ``trace``
        (the function's row or sequence position), ``index`` (first sample
        at or above ``on``), ``end_index`` (last sample before the function
        falls below ``off``), all int64, and ``strength`` (the function's
        maximum between them). For one function,
        `numpy.column_stack((r["index"], r["end_index"]))` is ObsPy's
        ``trigger_onset`` result.

    Examples
    --------
    ```python
    import numpy as np

    from seis import pick

    x = np.random.default_rng(0).normal(size=6000)
    x[3000:] *= 10.0
    cf = pick.characteristic_arrays(x, 100.0, "recursive")
    r = pick.trigger_onset_arrays(cf, 100.0, on=3.5, off=1.5)
    r["index"], r["end_index"]
    ```
    """
    kw = _given(
        "trigger",
        {"max_length": max_length, "delete_long": delete_long},
        "trigger_onset_arrays",
    )
    arrays = _array_traces(cf)
    r = _pick.trigger_onset(
        arrays, _rates(sampling_rate, len(arrays)), on=on, off=off, **kw
    )
    return _trigger_dict(r)


# ------------------------------------------------------------ filterpicker


@cite("lomax2012")
def filterpicker_arrays(data, sampling_rate, **params) -> dict[str, np.ndarray]:
    """
    FilterPicker on arrays (see `filterpicker()`).

    Parameters
    ----------
    data : numpy.ndarray or sequence of numpy.ndarray
        A numpy array (1-D, or 2-D with one trace per row) or a sequence of
        1-D arrays.
    sampling_rate : float or array_like
        Samples per second, one, or one per trace.
    **params
        ``filter_window``, ``long_window``, ``up_window`` (s),
        ``trigger_threshold``, ``pick_threshold``, ``period_ratio`` and
        ``legacy_filterpicker110``, as for `filterpicker()`; see
        ``DEFAULTS["filterpicker"]``.

    Returns
    -------
    dict of numpy.ndarray
        One entry per pick: ``trace``, ``index`` (pick sample), ``trigger``
        (trigger sample), ``uncertainty`` (s), ``polarity`` (1 up, -1 down,
        0 undecidable), ``strength``, ``band`` and ``period`` (s).
    """
    arrays = _array_traces(data)
    r = _pick.filterpicker(
        arrays,
        _rates(sampling_rate, len(arrays)),
        **_given("filterpicker", params, "filterpicker_arrays"),
    )
    return dict(r)


@cite("lomax2012")
def filterpicker(
    stream, *, phases: Mapping[str, str | None] | None = None, **params
) -> pd.DataFrame:
    r"""
    Pick onsets with FilterPicker (Lomax, Satriano & Vassallo, 2012).

    The data are differenced and filtered into bands of corner periods
    ``Δt, 2Δt, 4Δt, ...`` up to the first at or above ``filter_window``;
    each band's envelope is
    compared with its running mean and deviation over ``long_window``, and
    the largest of these characteristic functions triggers where it exceeds
    ``trigger_threshold``. The trigger becomes a pick when the function's
    mean over the next ``up_window`` exceeds ``pick_threshold``; the pick is
    the last sample before the trigger where the trigger band was still at
    its background level.

    Triggers in the first ``long_window`` (5 s by default) of each trace
    are ignored while the running averages warm up, as in filterpicker
    1.1.0. That does not cover a longer taper: the rising amplitude of a
    5% taper on a 2-minute trace (6 s) can trigger just after the warm-up.
    Keep tapers shorter than ``long_window`` or drop picks inside them (see
    the picking guide).

    Parameters
    ----------
    stream : obspy.Stream, obspy.Trace or sequence of obspy.Trace
        An ObsPy Stream, Trace or sequence of traces.
    phases : Mapping[str, str], optional
        Phase hint by component (see `trigger()`; default only vertical
        components, as P).
    **params
        ``filter_window``, ``long_window``, ``up_window`` (s),
        ``trigger_threshold``, ``pick_threshold``, ``period_ratio`` and
        ``legacy_filterpicker110`` (reproduce filterpicker 1.1.0); see
        ``DEFAULTS["filterpicker"]``.

    Returns
    -------
    pandas.DataFrame
        A pick table with the pick ``uncertainty`` (s, the time from pick to
        trigger) and ``polarity``; ``strength`` is the characteristic function
        at the trigger and ``period`` the trigger band's corner period.

    Notes
    -----
    Band $n$ has the corner period $T_n = r^n\,\Delta t$ ($r$ is
    ``period_ratio``) and the filtered signal $Y_n$. Its characteristic
    function compares the envelope $E_n = Y_n^2$ with its running mean and
    standard deviation over ``long_window`` (Lomax et al., 2012, eqs. 6 and
    7), and the summary function is the largest:

    $$
    F_n(i) = \frac{E_n(i) - \langle E_n \rangle(i-1)}{\langle \sigma(E_n) \rangle(i-1)},
    \qquad F(i) = \max_n F_n(i),
    $$

    with $F_n$ below 1 set to 0 and above $5 S_1$ set to $5 S_1$. A trigger
    at sample $i$, where $F(i) > S_1$ (``trigger_threshold``), is a pick when
    $\sum_{j=i}^{i+n_\mathrm{up}-1} F(j) > S_2\, n_\mathrm{up}$
    (``pick_threshold``, $n_\mathrm{up}$ the samples of ``up_window``). The
    ``uncertainty`` is $\max(t_\mathrm{trig} - t_\mathrm{pick},\ T_k/40,\ \Delta t)$
    for the trigger band $k$. The filters and the rest are in the
    [About the pickers](../about/pick.qmd) note.
    """
    params = _given("filterpicker", params, "filterpicker")
    params.pop("on", None)
    params.pop("off", None)
    picked = _phased(split_traces(stream), phases)
    traces = [tr for tr, _ in picked]
    r = _pick.filterpicker(
        [_data(tr) for tr in traces],
        np.array([tr.stats.sampling_rate for tr in traces], dtype=np.float64),
        **params,
    )
    return _table(
        "filterpicker",
        traces,
        r["trace"],
        r["index"],
        [picked[i][1] for i in r["trace"]],
        uncertainty=r["uncertainty"],
        polarity=[_POLARITY[int(p)] for p in r["polarity"]],
        strength=r["strength"],
        period=r["period"],
    )


# -------------------------------------------------------------------- baer


@cite("baer1987", *OBSPY)
def baer_arrays(data, sampling_rate, **params) -> dict[str, np.ndarray]:
    """
    Baer-Kradolfer picks of arrays (see `baer()`).

    Parameters
    ----------
    data : numpy.ndarray or sequence of numpy.ndarray
        A numpy array (1-D, or 2-D with one trace per row) or a sequence of
        1-D arrays.
    sampling_rate : float or array_like
        Samples per second, one, or one per trace.
    **params
        ``max_down``, ``min_up``, ``noise_window`` and ``amplitude_window``
        (s), ``trigger_threshold`` and ``update_threshold``, as for `baer()`;
        see ``DEFAULTS["baer"]``.

    Returns
    -------
    dict of numpy.ndarray
        At most one entry per trace: ``trace``, ``index``, ``polarity`` (1,
        -1, 0), ``quality`` (0 best to 4) and ``amplitude_ratio``.
    """
    arrays = _array_traces(data)
    r = _pick.baer(
        arrays,
        _rates(sampling_rate, len(arrays)),
        **_given("baer", params, "baer_arrays"),
    )
    return dict(r)


@cite("baer1987", *OBSPY)
def baer(
    stream, *, phases: Mapping[str, str | None] | None = None, **params
) -> pd.DataFrame:
    r"""
    The first P onset of each trace by the Baer & Kradolfer (1987) picker.

    The picker is ObsPy's ``pk_baer``.

    Parameters
    ----------
    stream : obspy.Stream, obspy.Trace or sequence of obspy.Trace
        An ObsPy Stream, Trace or sequence of traces.
    phases : Mapping[str, str], optional
        Phase hint by component (see `trigger()`).
    **params
        See ``DEFAULTS["baer"]``. Times in s (ObsPy's in samples):

        - ``max_down`` (``tdownmax``): time the function may drop below
          the trigger threshold;
        - ``min_up`` (``tupevent``): time a trigger must last to become a
          pick;
        - ``trigger_threshold`` (``thr1``): trigger threshold;
        - ``update_threshold`` (``thr2``): threshold below which the noise
          statistics are updated;
        - ``noise_window`` (``preset_len``): initial noise estimate;
        - ``amplitude_window`` (``p_dur``): window of the amplitude ratio.

    Returns
    -------
    pandas.DataFrame
        A pick table with ``polarity``, ``onset`` (impulsive for quality 0 or
        1, else emergent) and ``strength``, the ratio of the maximum amplitude
        up to ``amplitude_window`` after the pick to the maximum up to the
        first sample above ``trigger_threshold`` (see the
        [About the pickers](../about/pick.qmd) note).

    Notes
    -----
    The characteristic function standardizes the envelope

    $$
    E_i = \big(u_i^2 + \omega_i\,\dot{u}_i^2\big)^2, \qquad
    \dot{u}_i = \frac{u_i - u_{i-1}}{\Delta t}, \qquad
    \omega_i = \frac{\sum_j u_j^2}{\sum_j \dot{u}_j^2},
    $$

    with sums over the noise window and the earlier samples ($\omega_i$ in
    s²), as $c_i = (E_i - \mu)/\sigma$, where
    $\mu$ and $\sigma$ are the mean and standard deviation of $E$ over the
    first two ``noise_window`` and the samples where $c$ stayed below
    ``update_threshold``. The pick is the first sample where $c_i$ exceeds
    ``trigger_threshold`` (after the first two ``noise_window``) of a
    trigger that lasts ``min_up``, with no drop longer than ``max_down``.
    """
    picked = _phased(split_traces(stream), phases)
    traces = [tr for tr, _ in picked]
    r = _pick.baer(
        [_data(tr) for tr in traces],
        np.array([tr.stats.sampling_rate for tr in traces], dtype=np.float64),
        **_given("baer", params, "baer"),
    )
    return _table(
        "baer",
        traces,
        r["trace"],
        r["index"],
        [picked[i][1] for i in r["trace"]],
        polarity=[_POLARITY[int(p)] for p in r["polarity"]],
        onset=["impulsive" if q <= 1 else "emergent" for q in r["quality"]],
        strength=r["amplitude_ratio"],
    )


# ------------------------------------------------------------------ ar_aic


@cite("leonard1999", "akazawa2004", *OBSPY)
def ar_aic_arrays(z, n, e, sampling_rate, **params) -> dict[str, np.ndarray]:
    """
    AR-AIC picks of three-component arrays (see `ar_aic()`).

    ``z``, ``n`` and ``e`` hold one trace each per station (1-D, 2-D rows or
    sequences of arrays).

    Parameters
    ----------
    z : numpy.ndarray or sequence of numpy.ndarray
        The vertical components.
    n : numpy.ndarray or sequence of numpy.ndarray
        The first horizontal components.
    e : numpy.ndarray or sequence of numpy.ndarray
        The second horizontal components.
    sampling_rate : float or array_like
        Samples per second, one, or one per station.
    **params
        ``low`` and ``high`` (band-pass corners, Hz), ``p_lta``, ``p_sta``,
        ``s_lta``, ``s_sta``, ``p_window``, ``s_window`` (s), ``p_order``,
        ``s_order`` (autoregressive orders), ``s_pick`` and ``legacy_obspy``,
        as for `ar_aic()`; see ``DEFAULTS["ar_aic"]``.

    Returns
    -------
    dict of numpy.ndarray
        One entry per station: ``p`` and ``s`` (samples, -1 for none) and
        ``s_component`` (1 for ``n``, 2 for ``e``).
    """
    zs, ns, es = _array_traces(z), _array_traces(n), _array_traces(e)
    r = _pick.ar_aic(
        zs,
        ns,
        es,
        _rates(sampling_rate, len(zs)),
        **_given("ar_aic", params, "ar_aic_arrays"),
    )
    return dict(r)


_HORIZONTALS = (("N", "E"), ("1", "2"))


def _overlap(a: Trace, b: Trace) -> float:
    """Seconds of time span the two traces share (negative: none)."""
    return min(a.stats.endtime, b.stats.endtime) - max(
        a.stats.starttime, b.stats.starttime
    )


def _stations(traces: list[Trace]):
    """
    Three-component groups ``(z, h1, h2)``: each vertical segment with the
    horizontal segments of its station and band that overlap it most, and
    the names of the groups left out, with the reason.
    """
    groups: dict[tuple, dict[str, list[Trace]]] = {}
    for tr in traces:
        s = tr.stats
        key = (s.network, s.station, s.location, s.channel[:-1])
        groups.setdefault(key, {}).setdefault(s.channel[-1:].upper(), []).append(tr)
    complete, skipped = [], []
    for key, comps in groups.items():
        name = ".".join(key[:3]) + "." + key[3] + "?"
        pair = next((p for p in _HORIZONTALS if p[0] in comps and p[1] in comps), None)
        if "Z" not in comps or pair is None:
            skipped.append(name)
            continue
        for z in comps["Z"]:
            h = [max(comps[c], key=lambda tr: _overlap(z, tr)) for c in pair]
            if any(_overlap(z, tr) <= 0 for tr in h):
                skipped.append(name)
            else:
                complete.append((z, h[0], h[1]))
    return complete, skipped


def _aligned(group: tuple[Trace, Trace, Trace]) -> list[Trace] | None:
    """The three traces trimmed to their common time span (new traces), or
    None when they do not share one sampling rate and sample grid."""
    if len({tr.stats.sampling_rate for tr in group}) > 1:
        return None
    st = SeisStream(list(group))
    start = max(tr.stats.starttime for tr in st)
    end = min(tr.stats.endtime for tr in st)
    st = st.trim(start, end, nearest_sample=True)
    # Equal sample indices must be equal times (1% of a sample).
    tolerance = 0.01 / group[0].stats.sampling_rate
    starts = [tr.stats.starttime for tr in st]
    if max(starts) - min(starts) > tolerance:
        return None
    npts = min(tr.stats.npts for tr in st)
    return [_derive(tr, tr.data[:npts]) for tr in st]


@cite("leonard1999", "akazawa2004", *OBSPY)
def ar_aic(stream, **params) -> pd.DataFrame:
    r"""
    P and S onsets of three-component stations by the AR-AIC picker.

    The picker is that of Akazawa (2004) and Leonard & Kennett (1999), ObsPy's
    ``ar_pick``.

    Traces are grouped by network, station, location and channel band (the
    channel code without its last letter); a group needs a vertical (``Z``)
    and two horizontals (``N`` and ``E``, or ``1`` and ``2``). Each vertical
    segment (gaps split traces) is paired with the horizontal segments that
    overlap it most, and the three are trimmed to their common span; they
    must have one sampling rate and sample grid. Groups without that are
    left out with a `StationSkippedWarning`.

    Parameters
    ----------
    stream : obspy.Stream or sequence of obspy.Trace
        An ObsPy Stream or sequence of traces.
    **params
        ``low`` and ``high`` (band-pass corners, Hz), ``p_lta``, ``p_sta``,
        ``s_lta``, ``s_sta``, ``p_window``, ``s_window`` (s), ``p_order``,
        ``s_order`` (autoregressive orders), ``s_pick`` and
        ``legacy_obspy`` (reproduce ObsPy 1.5.2); see ``DEFAULTS["ar_aic"]``.

    Returns
    -------
    pandas.DataFrame
        A pick table: a P pick on the vertical and an S pick on the horizontal
        with the larger amplitude, where found.

    Warns
    -----
    StationSkippedWarning
        For groups left out (no vertical and two horizontals at the same
        time, or components of different sampling rates or sample times).

    Notes
    -----
    On the cubed trace $w_i$ of a search window, autoregressive models of
    order $M$ (``p_order``, ``s_order``) are fitted by Burg's method to its
    first $L$ samples (``p_window``, ``s_window``), forward, and to its last
    $L$, backward. With $\sigma_f^2(k)$ the mean squared forward prediction
    error over the $L$ samples before sample $k$ and $\sigma_b^2(k)$ the
    backward one over the $L$ samples after it ($L$ samples later in the
    first, filtered P pass), the onset is $\hat{k} - L$,
    where $\hat{k}$ minimizes

    $$
    C(k) = -2\ln\sigma_f^2(k) - 2\ln\sigma_b^2(k),
    $$

    the criterion of ObsPy's ``arpicker.c``. ``legacy_obspy=True`` keeps
    ObsPy's prediction, which includes the predicted sample, and its
    acceptance of negative $C$ only. The search windows are in the
    [About the pickers](../about/pick.qmd) note.
    """
    found, skipped = _stations(split_traces(stream))
    aw.warn_events(
        StationSkippedWarning,
        "left out: no vertical and two horizontals at the same time",
        skipped,
        noun="station(s)",
    )
    aligned = [(g, _aligned(g)) for g in found]
    aw.warn_events(
        StationSkippedWarning,
        "left out: components of different sampling rates or sample times",
        [g[0].id for g, a in aligned if a is None],
        noun="station(s)",
    )
    groups = [a for _, a in aligned if a is not None]
    rates = np.array([g[0].stats.sampling_rate for g in groups], dtype=np.float64)
    r = _pick.ar_aic(
        [_data(g[0]) for g in groups],
        [_data(g[1]) for g in groups],
        [_data(g[2]) for g in groups],
        rates,
        **_given("ar_aic", params, "ar_aic"),
    )
    traces, trace, index, hint = [], [], [], []
    for i, g in enumerate(groups):
        for phase, k, tr in (
            ("P", r["p"][i], g[0]),
            ("S", r["s"][i], g[int(r["s_component"][i])]),
        ):
            if k >= 0:
                trace.append(len(traces))
                traces.append(tr)
                index.append(k)
                hint.append(phase)
    return _table(
        "ar_aic", traces, np.array(trace, dtype=np.int64), np.array(index), hint
    )


# ------------------------------------------------------------------ refine


def _window(window) -> dict[str, float]:
    if window is None:
        return {}
    before, after = window
    return {"before": float(before), "after": float(after)}


@cite("maeda1985")
def refine_arrays(data, sampling_rate, index, *, trace=None, window=None) -> np.ndarray:
    """
    AIC onsets (Maeda, 1985) near given samples of arrays.

    For each index, the onset is at the minimum of the AIC function over
    ``window`` around it.

    Parameters
    ----------
    data : numpy.ndarray or sequence of numpy.ndarray
        A numpy array (1-D, or 2-D with one trace per row) or a sequence of
        1-D arrays.
    sampling_rate : float or array_like
        Samples per second, one, or one per trace.
    index : array_like of int
        The samples to refine.
    trace : array_like of int, optional
        Each index's trace (default 0).
    window : tuple of float, optional
        ``(before, after)`` seconds around each index (default
        ``DEFAULTS["refine"]``).

    Returns
    -------
    numpy.ndarray
        The new samples (int64), -1 where none is found.
    """
    arrays = _array_traces(data)
    index = np.ascontiguousarray(index, dtype=np.int64)
    trace = (
        np.zeros(len(index), dtype=np.int64)
        if trace is None
        else np.ascontiguousarray(trace, dtype=np.int64)
    )
    return _pick.refine(
        arrays, _rates(sampling_rate, len(arrays)), trace, index, **_window(window)
    )


@cite("maeda1985")
def refine(stream, picks: pd.DataFrame, *, window: Sequence[float] | None = None):
    r"""
    Refine pick times with the AIC onset (Maeda, 1985) of their traces.

    For each pick, its trace (see Notes) is cut to ``window = (before,
    after)`` seconds around it (``DEFAULTS["refine"]``: 1 s before, 0.5 s
    after), and the pick moves to the first sample after the minimum of
    the AIC function, which splits the window into a quieter and a louder
    part. Useful after any trigger, whose onset comes late.

    Parameters
    ----------
    stream : obspy.Stream, obspy.Trace or sequence of obspy.Trace
        The traces of the picks.
    picks : pandas.DataFrame
        A pick table with ``network``, ``station`` and ``time`` columns
        (anything `seis.core.times.to_datetime64()` reads, numbers as
        seconds since 1970), and optionally ``location``, ``channel`` and
        ``phase_hint`` (SeisBench's pick tables have no channel).
    window : sequence of float, optional
        ``(before, after)`` seconds around each pick (default
        ``DEFAULTS["refine"]``: 1 s before, 0.5 s after).

    Returns
    -------
    pandas.DataFrame
        A copy of ``picks`` with the new times, its ``time`` column as
        ``datetime64[ns]`` (UTC). Picks where the AIC has no minimum (a
        constant window) are kept unchanged.

    Raises
    ------
    ValueError
        If ``picks`` lacks a required column.

    Warns
    -----
    PickSkippedWarning
        Picks without a trace are kept unchanged with a warning.

    Notes
    -----
    For the $n$ samples $u_1, \dots, u_n$ of the window, the AIC of a split
    after sample $k$ is, as ObsPy's ``aic_simple`` computes it,

    $$
    \mathrm{AIC}(k) = k \ln \operatorname{var}(u_1, \dots, u_k)
    + (n - k - 1) \ln \operatorname{var}(u_{k+1}, \dots, u_n),
    $$

    with variances of ddof 0, and the new pick is sample $\hat{k} + 1$ for
    the $\hat{k}$ with the smallest finite AIC among $2 \le k \le n - 2$.

    A pick's trace is a trace of its station whose location and band and
    instrument codes are the pick's (where the pick has them; a trace of
    exactly the pick's location, an empty one too, before any other) and
    that holds the pick's time (of overlapping traces, the one in which
    the pick is farthest from the ends), as `polarity()` finds it. Its
    component is the pick's own (the last letter of a three-letter
    channel code); a pick without one is refined on the first component
    holding it of those of its phase hint in `seis.waveform.CHANNELS`
    (P on Z; S on N, E, 1, then 2).
    """
    require_columns(picks, ("network", "station", "time"), "picks")
    out = picks.copy()
    traces = split_traces(stream)
    rows, trace, index, missing = C.find_traces(
        traces, out, range(len(out)), C.components(out)
    )
    aw.warn_events(
        PickSkippedWarning,
        "kept unchanged: no trace holds them",
        C.pick_labels(out.iloc[missing]),
        noun="pick(s)",
    )
    new = _pick.refine(
        [_data(tr) for tr in traces],
        np.array([tr.stats.sampling_rate for tr in traces], dtype=np.float64),
        trace,
        np.round(index).astype(np.int64),
        **_window(window),
    )
    ok = new >= 0
    times = np.atleast_1d(to_datetime64(out["time"])).copy()
    times[rows[ok]] = _times(traces, trace[ok], new[ok])
    out["time"] = times
    return out


# ---------------------------------------------------------------- polarity

#: The keywords of `polarity()` passed to the binding.
_POLARITY_KEYWORDS = (
    "method",
    "min_probability",
    "pick_uncertainty",
    "pick_offset",
    "noise_window",
    "window",
)


@cite("pugh2016", "lomax2012")
def polarity_arrays(
    data,
    sampling_rate,
    pick_index,
    pick_uncertainty=None,
    *,
    trace=None,
    method: str | None = None,
    min_probability: float | None = None,
    pick_offset: float | None = None,
    noise_window: float | None = None,
    window: float | None = None,
    _debug_input_addresses: bool = False,
) -> dict[str, np.ndarray]:
    """
    First-motion polarities of picks on arrays (see `polarity()`).

    Parameters
    ----------
    data : numpy.ndarray or sequence of numpy.ndarray
        A numpy array (1-D, or 2-D with one trace per row) or a sequence of
        1-D arrays.
    sampling_rate : float or array_like
        Samples per second, one, or one per trace.
    pick_index : array_like of float
        The picks' sample positions (fractional) from each trace's first
        sample.
    pick_uncertainty : float or array_like of float, optional
        Standard deviation of each pick time (s), one for all or one per
        pick; NaN or ``None`` takes ``DEFAULTS["polarity"]["pick_uncertainty"]``.
        Used by ``"pugh"`` only.
    trace : array_like of int, optional
        Each pick's trace (default 0).
    method : str, optional
        As for `polarity()`.
    min_probability, pick_offset, noise_window, window : float, optional
        As for `polarity()`.

    Returns
    -------
    dict of numpy.ndarray
        One entry per pick: ``polarity`` (1 up, -1 down, 0 undecidable or
        not measured), ``p_up`` and ``p_down`` (the probabilities of an up
        and a down first motion; NaN for ``"sign"`` and for picks not
        measured) and ``status`` (`POLARITY_STATUS`, 0: measured), int64
        and float64.

    Examples
    --------
    ```python
    import numpy as np

    from seis import pick

    rng = np.random.default_rng(0)
    t = np.arange(1000) / 100.0
    x = np.where(t >= 5.0, -np.sin(2 * np.pi * 5 * (t - 5.0)), 0.0)
    x += 0.05 * rng.standard_normal(1000)
    r = pick.polarity_arrays(x, 100.0, [500.0], 0.01)
    r["polarity"], r["p_down"]  # (array([-1]), array([0.848...]))
    ```
    """
    params = DEFAULTS["polarity"].collect(
        locals(),
        ("method", "min_probability", "pick_offset", "noise_window", "window"),
    )
    arrays = _array_traces(data)
    index = np.ascontiguousarray(pick_index, dtype=np.float64)
    trace = (
        np.zeros(len(index), dtype=np.int64)
        if trace is None
        else np.ascontiguousarray(trace, dtype=np.int64)
    )
    uncertainty = None
    if pick_uncertainty is not None:
        u = np.asarray(pick_uncertainty, dtype=np.float64)
        uncertainty = np.full(len(index), float(u)) if u.ndim == 0 else u
    r = _pick.polarity(
        arrays,
        _rates(sampling_rate, len(arrays)),
        trace,
        index,
        uncertainty,
        _debug_input_addresses=_debug_input_addresses,
        **params,
    )
    return dict(r)


def _check_own_uncertainties(data, rates, p, r: dict, params: dict) -> None:
    """
    One `PickUncertaintyWarning` when most measured picks are undecidable
    and measuring those with their own time uncertainties again with the
    default uncertainty decides most of them.
    """
    status = np.asarray(r["status"])
    measured = status == 0
    undecidable = measured & (np.asarray(r["polarity"]) == 0)
    n_undecidable = int(undecidable.sum())
    if 2 * n_undecidable <= int(measured.sum()):
        return
    again = np.flatnonzero(undecidable & np.isfinite(p.uncertainty))
    if not len(again):
        return
    r2 = _pick.polarity(data, rates, p.trace[again], p.index[again], None, **params)
    n_fixed = int((np.asarray(r2["polarity"]) != 0).sum())
    if 2 * n_fixed > n_undecidable:
        default = DEFAULTS["polarity"]["pick_uncertainty"]
        median = float(np.median(p.uncertainty[again]))
        aw.warn(
            PickUncertaintyWarning,
            f"{n_undecidable} of {int(measured.sum())} measured picks are "
            f"undecidable, and {n_fixed} of the {len(again)} of them with their "
            f"own time uncertainties (median {median:g} s) would be decided "
            f"with {default:g} s: "
            "uncertainties that are not onset-time errors (such as a catalog's "
            "weight classes) spread the onset too wide; pass pick_uncertainty= "
            "to set every pick's",
        )


@cite("pugh2016", "lomax2012")
def polarity(
    stream,
    picks,
    *,
    method: str | None = None,
    min_probability: float | None = None,
    pick_uncertainty: float | None = None,
    pick_offset: float | None = None,
    noise_window: float | None = None,
    window: float | None = None,
    overwrite: bool | None = None,
):
    r"""
    Find the first-motion polarities of picks from their waveforms.

    The picks are not moved: pick first (any picker, or analyst picks),
    then measure their polarity. P picks only (by phase hint; in a
    catalog, a pick without one takes the phase of the arrival of its
    event's reference origin that uses it, as for the locators); each is
    measured on the vertical (``Z``) trace of its station that holds it,
    which must be positive up (a first motion up is ``"positive"``,
    compression).

    Parameters
    ----------
    stream : obspy.Stream, obspy.Trace or sequence of obspy.Trace
        The waveforms, measured as given (filter them first if needed;
        traces with gaps are split at them).
    picks : Catalog, EventTables or pandas.DataFrame
        The picks: a catalog (anything `seis.core.tables.to_tables()`
        reads: ObsPy, obsplus pydantic, `EventTables`) or a pick table (the
        columns of the pick schema, as `filterpicker()` returns; at least
        ``network``, ``station``, ``time`` and ``phase_hint``). A table's
        polarity column of another dtype (categorical, float) takes the
        labels too.
    method : str, optional
        ``"pugh"`` (default): the probabilities of an up and a down first
        motion from the amplitude change to the next turning point after
        the pick, the noise before it and the pick-time uncertainty (Pugh
        et al., 2016). ``"sign"``: the sign of the sum of the first
        differences over ``window`` after the pick, undecidable unless its
        magnitude exceeds 0.66 times the sum of their magnitudes
        (FilterPicker's rule); no probabilities.
    min_probability : float, optional
        ``"pugh"``: the probability (0.5 to 1) at or above which a polarity
        is positive or negative; below it, undecidable (default
        ``DEFAULTS["polarity"]["min_probability"]``, 0.7).
    pick_uncertainty : float, optional
        ``"pugh"``: the standard deviation (s) of every pick's time, which
        replaces the picks' own. By default each pick takes its own: its
        ``time_errors`` uncertainty, else the mean of its lower and upper
        uncertainties, as a standard deviation (divided by the normal
        quantile of its confidence level: 1.96 at 95 %; one without a
        level is one), else ``DEFAULTS["polarity"]["pick_uncertainty"]``
        (0.01 s). Set it for picks whose uncertainties are not onset-time
        errors, such as a network catalog's weight classes (0.03 to 0.5 s),
        which make most polarities undecidable.
    pick_offset : float, optional
        ``"pugh"``: the mean of the onset time after the pick, in pick-time
        standard deviations (default 1): pickers and analysts pick the
        onset, so the first motion follows the pick. 0 centres the onset
        time on the pick; negative values suit pickers that pick late.
    noise_window : float, optional
        ``"pugh"``: length (s) of the noise window, which ends where the
        onset-time window starts, 10 pick-time standard deviations before
        its mean (default 1 s).
    window : float, optional
        ``"sign"``: length (s) of the window after the pick (default
        0.03 s).
    overwrite : bool, optional
        Replace polarities the picks already have (default False: keep
        them; their probabilities are still added).

    Returns
    -------
    Catalog, EventTables or pandas.DataFrame
        The kind of ``picks``, with the polarities measured:
        ``"positive"``, ``"negative"`` or ``"undecidable"``. A pick table
        gets the columns ``p_up`` and ``p_down`` (the probabilities of an
        up and a down first motion; NaN where not measured and for
        ``"sign"``). In a catalog the probabilities go in a comment of each
        pick, which replaces an earlier one: `POLARITY_COMMENT`, as in
        ``"seis.pick.polarity pugh: p_up=0.981234 p_down=0.018766"``
        (a ``"sign"`` polarity written over one removes it). Picks not
        measured are unchanged. ``picks`` itself is not changed.

    Warns
    -----
    PickSkippedWarning
        One per reason for the picks left unchanged: not P picks, no
        vertical trace of their station holding them, or a
        `POLARITY_STATUS` (a window outside the trace, non-finite samples,
        a negative or infinite pick uncertainty).
    PickUncertaintyWarning
        ``"pugh"`` with the picks' own uncertainties: most picks are
        undecidable, and at least as many again would be decided with
        ``DEFAULTS["polarity"]["pick_uncertainty"]`` (pass
        ``pick_uncertainty=`` to set every pick's).

    Notes
    -----
    ``"pugh"``: for an onset at time $t$, the probability of an up first
    motion is (Pugh et al., 2016, eq. 8)

    $$
    P_+(t) = \frac{1}{2}\left[1 + \operatorname{erf}\!\left(
    \frac{\mathrm{pol}(t)\,\Delta(t)}{2\sigma}\right)\right],
    $$

    where $\mathrm{pol}(t)\,\Delta(t)$ is the signed amplitude change from
    the turning point of the trace before $t$ to the one after it and
    $\sigma$ the standard deviation of the noise window. ``p_up`` is its
    mean over a normal onset time of mean $\tau + \delta\,\sigma_\tau$ and
    standard deviation $\sigma_\tau$ within $10\,\sigma_\tau$ (eqs. 9-14
    and 18), where $\tau$ is the pick time, $\sigma_\tau$ its uncertainty
    and $\delta$ is ``pick_offset``; ``p_down = 1 - p_up``.

    A pick's trace is the vertical trace of its station whose location
    and band and instrument codes are the pick's (where the pick has
    them) and that holds the pick's time (of overlapping traces, the one
    in which the pick is farthest from the ends), as in
    `seis.waveform.correlation_differential_times()`. The method and its
    validation are in the [About the pickers](../about/pick.qmd)
    note. Picks run in parallel in Rust; the results do not depend on the
    number of threads.

    Examples
    --------
    ```python
    import numpy as np

    import seis
    from seis import pick

    rng = np.random.default_rng(0)
    t = np.arange(3000) / 100.0
    x = np.where(t >= 10.0, np.sin(2 * np.pi * 4 * (t - 10.0)), 0.0)
    x += 0.05 * rng.standard_normal(3000)
    st = seis.Stream([seis.Trace(x, header={"station": "A", "channel": "HHZ",
                                              "sampling_rate": 100.0})])
    picks = pick.filterpicker(st)
    picks = pick.polarity(st, picks, overwrite=True)
    picks[["time", "polarity", "p_up", "p_down"]]
    ```
    """
    params = DEFAULTS["polarity"].collect(locals(), _POLARITY_KEYWORDS)
    _pick.check_params("polarity", **params)
    overwrite = DEFAULTS["polarity"]["overwrite"] if overwrite is None else overwrite
    if not isinstance(overwrite, (bool, np.bool_)):
        raise ValueError(f"overwrite must be True or False, not {overwrite!r}")
    rows = C.read_picks(picks)
    p = C.plan(split_traces(stream), rows)
    data = [_data(tr) for tr in p.traces]
    rates = np.array([tr.stats.sampling_rate for tr in p.traces], dtype=np.float64)
    # A given pick_uncertainty replaces the picks' own (the binding fills
    # every pick with it when no per-pick values are given).
    own = None if pick_uncertainty is not None else p.uncertainty
    r = _pick.polarity(data, rates, p.trace, p.index, own, **params)
    method = params.get("method", DEFAULTS["polarity"]["method"])
    if method == "pugh" and own is not None:
        _check_own_uncertainties(data, rates, p, r, params)
    res = C.results(rows.picks, p, r, POLARITY_STATUS, bool(overwrite), method)
    if rows.kind == "frame":
        return C.write_frame(picks, res)
    if rows.kind == "tables":
        assert rows.tables is not None
        return C.write_tables(rows.tables, res)
    return C.write_objects(picks, rows, res)
