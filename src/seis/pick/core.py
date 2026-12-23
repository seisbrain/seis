"""Characteristic functions, triggers and pickers on waveforms and arrays."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from functools import partial
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from seis._seis import pick as _pick
from seis.citations import cite
from seis.citations._bib import OBSPY
from seis.core import _arrays, _lanes, _warn
from seis.core import tables as T
from seis.core._checks import require_columns
from seis.core._params import Defaults, method_params, reject_unknown
from seis.core.times import to_datetime64
from seis.pick import _catalog as C
from seis.warnings import (
    PickSkippedWarning,
    PickUncertaintyWarning,
    StationSkippedWarning,
    SuspectPickWarning,
)

DEFAULTS = Defaults(_pick.DEFAULTS)
"""
Defaults of the parameters left ``None``, from the Rust binding, by
method: ``"classic"``, ``"recursive"``, ``"delayed"``, ``"carl"``,
``"z"`` and ``"filterpicker"`` (their parameters and trigger thresholds
``on`` and ``off``), ``"baer"``, ``"ar_aic"``, ``"refine"``,
``"trigger"`` (``max_length`` in seconds, ``inf`` for no limit, and
``delete_long``), ``"phases"``, the phase hint by component, and
``"polarity"`` (the keywords of `polarity()`).
"""

METHODS = tuple(_pick.METHODS)
"""Methods of `characteristic()` and `trigger()`."""

#: The parameters of each method.
_KEYWORDS = {m: set(DEFAULTS[m]) - {"on", "off"} for m in METHODS}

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


def _given(section: str, params: Mapping[str, Any], function: str) -> dict[str, Any]:
    """The parameters of ``DEFAULTS[section]`` that are not None
    (``TypeError`` for others)."""
    unknown = {k: v for k, v in params.items() if k not in DEFAULTS[section]}
    # ObsPy's order of the words (lta_p), which reads as seconds in lta_s
    swapped = {k: "_".join(reversed(k.split("_"))) for k in unknown}
    replaced = {k: f"use {v}" for k, v in swapped.items() if v in DEFAULTS[section]}
    reject_unknown(function, unknown, replaced)
    return DEFAULTS[section].collect(params, params)


def _phased(waveforms, phases: Mapping[str, str | None] | None):
    """The lanes whose component (last letter of the channel code) is in
    the rule, with the phase hint of each ("" for a component mapped to
    None or "", which is picked without a hint). One warning counts the
    lanes without a channel code, unless the rule has the component ""."""
    rule = DEFAULTS["phases"] if phases is None else phases
    rule = {str(k).upper(): "" if v is None else str(v) for k, v in rule.items()}
    lanes = _lanes.lanes(_of_components(waveforms, {*rule, ""}))
    if "" not in rule:
        C.warn_unnamed(lanes, ', or pick them with phases={"": "P"}')
    hints = [rule.get(channel[-1:].upper()) for channel in lanes.channel]
    kept = [k for k, hint in enumerate(hints) if hint is not None]
    return lanes.take(kept), [hints[k] for k in kept]


def _of_components(waveforms, components: set[str]):
    """``waveforms`` without the traces of ObsPy's that are of other components:
    they are not copied into patches, and may be ones that no patch can hold."""
    if isinstance(waveforms, list | tuple):
        return [_of_components(item, components) for item in waveforms]
    obspy = sys.modules.get("obspy")  # (an object of it exists only if imported)
    if obspy is None or not isinstance(waveforms, obspy.Stream | obspy.Trace):
        return waveforms
    traces = [waveforms] if isinstance(waveforms, obspy.Trace) else waveforms
    return [tr for tr in traces if tr.stats.channel[-1:].upper() in components]


# ----------------------------------------------------------------- outputs


def _table(
    method: str,
    lanes: _lanes.Lanes,
    lane,
    index,
    phase_hint: Sequence[str],
    *,
    uncertainty=None,
    polarity=None,
    onset=None,
    strength=None,
    end_index=None,
    period=None,
) -> pd.DataFrame:
    """The pick table of picks at samples ``index`` of lanes ``lane``."""
    n = len(lane)
    nan = np.full(n, np.nan)
    df = T.new_rows(
        "picks",
        "pick",
        time=lanes.times(index, lane),
        **lanes.codes(lane),
        phase_hint=list(phase_hint),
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
        else lanes.times(end_index, lane)
    )
    df["period"] = nan if period is None else np.asarray(period, dtype=float)
    return df.sort_values("time", kind="stable", ignore_index=True)


def empty_picks() -> pd.DataFrame:
    """An empty pick table with the columns of every pick table here."""
    return _table("none", _lanes.lanes([]), [], [], [])


# --------------------------------------------------------- characteristic


@cite("allen1978", "withers1998", "johnson1995", "lomax2012", *OBSPY)
def characteristic(waveforms, method: str = "recursive", **params):
    r"""
    Characteristic functions of waveforms.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: a stream, or a `seis.Patch` or `seis.Spool` (anything
        `seis.spool()` reads). A trace with gaps (masked samples) is split
        at them, each part computed on its own.
    method : str, default "recursive"
        ``"classic"`` (Allen, 1978), ``"recursive"`` (Withers et al.,
        1998), ``"delayed"`` (Withers et al., 1998), ``"carl"`` (Earthworm's
        carlSTAtrig), ``"z"`` (Z-detector) or ``"filterpicker"`` (the
        summary function of Lomax et al., 2012).
    **params
        The method's parameters, in seconds where they are windows; see
        ``DEFAULTS[method]`` (``on`` and ``off`` are for `trigger()`).

    Returns
    -------
    Patch or Spool
        The functions (float64) with the coordinates of the waveforms: a
        patch for a patch, else a spool. All of them are held in memory: for
        a spool that does not fit, loop over its patches.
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
    $i < n_s + n_l + 50$ (ObsPy's has a sign error and gives other
    ratios). ``lta`` must not be shorter than ``sta``, except in
    ``"recursive"``. ``"z"``: the sum of $u_j^2$ over the $n_s$ samples
    before $i$, minus its mean over the trace and divided by its standard
    deviation. ``"carl"`` and ``"filterpicker"`` are written out, with the
    others, in the [About the pickers](../about/pick.qmd) note.

    Examples
    --------
    ```python
    from seis import examples, pick

    spool = examples.make_source().waveforms  # a patch of three channels a record
    cf = pick.characteristic(spool, "classic", sta=0.5, lta=10.0)
    cf_z = pick.characteristic(spool.select(channel="*Z"), "classic")
    ```
    """
    try:
        lanes = _lanes.lanes(waveforms)
    except TypeError as e:
        raise TypeError(f"{e}; use characteristic_arrays for numpy arrays") from None
    kw = method_params("characteristic", method, _KEYWORDS, params)
    data = lanes.data
    cfs = _pick.characteristic(
        data, lanes.rate, method, stack=isinstance(data, np.ndarray), **kw
    )
    # (every function but carl's is a ratio)
    return lanes.like(cfs, **({} if method == "carl" else {"data_units": None}))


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
    kw = method_params("characteristic_arrays", method, _KEYWORDS, params)
    arrays = _arrays.traces(data)
    rates = _arrays.rates(sampling_rate, len(arrays))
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
        Longest trigger (s); see `trigger()`. Default ``inf``, no limit.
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
    kw = method_params("trigger_arrays", method, _KEYWORDS, params)
    kw.update(
        _given(
            "trigger",
            {"max_length": max_length, "delete_long": delete_long},
            "trigger_arrays",
        )
    )
    arrays = _arrays.traces(data)
    r = _pick.trigger(
        arrays, _arrays.rates(sampling_rate, len(arrays)), method, on=on, off=off, **kw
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
    waveforms,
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
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: a stream, or a `seis.Patch` or `seis.Spool` (anything
        `seis.spool()` reads). Gaps (masked samples) split traces.
    method : str, default "recursive"
        One of `METHODS` (see `characteristic()`).
    on, off
        Thresholds (``off <= on``); ``None`` takes ``DEFAULTS[method]``.
    max_length
        Longest trigger (s); a longer one ends after ``max_length`` (a new
        one can start where the function is above ``on`` again), or with
        ``delete_long`` is dropped. Default ``inf``, no limit.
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
        that are not phases: ``{"Z": None}``. The component ``""`` is that of
        channels without a code.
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

    Warns
    -----
    ChannelSkippedWarning
        For channels without a channel code, which are left out unless
        ``phases`` has the component ``""``.
    """
    kw = method_params("trigger", method, _KEYWORDS, params)
    kw.update(
        _given(
            "trigger", {"max_length": max_length, "delete_long": delete_long}, "trigger"
        )
    )
    lanes, hints = _phased(waveforms, phases)
    r = lanes.in_parts(partial(_pick.trigger, method=method, on=on, off=off, **kw))
    return _table(
        method,
        lanes,
        r["trace"],
        r["on"],
        [hints[k] for k in r["trace"]],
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
        ``delete_long`` is dropped. Default ``inf``, no limit. ObsPy's ``max_len``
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
    arrays = _arrays.traces(cf)
    r = _pick.trigger_onset(
        arrays, _arrays.rates(sampling_rate, len(arrays)), on=on, off=off, **kw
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
    arrays = _arrays.traces(data)
    r = _pick.filterpicker(
        arrays,
        _arrays.rates(sampling_rate, len(arrays)),
        **_given("filterpicker", params, "filterpicker_arrays"),
    )
    return dict(r)


@cite("lomax2012")
def filterpicker(
    waveforms, *, phases: Mapping[str, str | None] | None = None, **params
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
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: a stream, or a `seis.Patch` or `seis.Spool` (anything
        `seis.spool()` reads). Gaps (masked samples) split traces.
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
    lanes, hints = _phased(waveforms, phases)
    r = lanes.in_parts(partial(_pick.filterpicker, **params))
    return _table(
        "filterpicker",
        lanes,
        r["trace"],
        r["index"],
        [hints[k] for k in r["trace"]],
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
    arrays = _arrays.traces(data)
    r = _pick.baer(
        arrays,
        _arrays.rates(sampling_rate, len(arrays)),
        **_given("baer", params, "baer_arrays"),
    )
    return dict(r)


@cite("baer1987", *OBSPY)
def baer(
    waveforms, *, phases: Mapping[str, str | None] | None = None, **params
) -> pd.DataFrame:
    r"""
    The first P onset of each trace by the Baer & Kradolfer (1987) picker.

    The picker is ObsPy's ``pk_baer``.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: a stream, or a `seis.Patch` or `seis.Spool` (anything
        `seis.spool()` reads). Gaps (masked samples) split traces.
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
    lanes, hints = _phased(waveforms, phases)
    r = lanes.in_parts(partial(_pick.baer, **_given("baer", params, "baer")))
    return _table(
        "baer",
        lanes,
        r["trace"],
        r["index"],
        [hints[k] for k in r["trace"]],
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
    zs, ns, es = _arrays.traces(z), _arrays.traces(n), _arrays.traces(e)
    r = _pick.ar_aic(
        zs,
        ns,
        es,
        _arrays.rates(sampling_rate, len(zs)),
        **_given("ar_aic", params, "ar_aic_arrays"),
    )
    return dict(r)


_HORIZONTALS = (("N", "E"), ("1", "2"))

#: Records longer than this (s) may hold more events than the one that
#: `ar_aic()` picks.
_LONG_RECORD = 300.0


def _stations(lanes: _lanes.Lanes) -> tuple[list[list[int]], list[str]]:
    """
    Three-component groups ``[z, h1, h2]``: each vertical lane with the
    horizontal ones of its instrument that overlap it most, and the names
    of the instruments left out. Refused where channels of one patch have
    the same codes, which do not say which horizontals are a vertical's.
    """

    def overlap(a: int, b: int) -> int:  # (ns; negative: none)
        return min(lanes.end[a], lanes.end[b]) - max(lanes.start[a], lanes.start[b])

    complete, skipped = [], []
    for key, found in lanes.by_instrument.items():
        name = ".".join(key) + "?"
        pair = next((p for p in _HORIZONTALS if p[0] in found and p[1] in found), None)
        if "Z" not in found or pair is None:
            skipped.append(name)
            continue
        for z in found["Z"]:
            h = [max(found[c], key=partial(overlap, z)) for c in pair]
            if any(overlap(z, k) <= 0 for k in h):
                skipped.append(name)
            else:
                complete.append([z, *h])
    lanes.check_codes(sorted({k for group in complete for k in group}))
    return complete, skipped


@cite("leonard1999", "akazawa2004", *OBSPY)
def ar_aic(waveforms, **params) -> pd.DataFrame:
    r"""
    P and S onsets of three-component stations by the AR-AIC picker.

    The picker is that of Akazawa (2004) and Leonard & Kennett (1999), ObsPy's
    ``ar_pick``. It gives one P and one S for each record, however long: cut
    windows around the events first.

    Traces are grouped by network, station, location and channel band (the
    channel code without its last letter); a group needs a vertical (``Z``)
    and two horizontals (``N`` and ``E``, or ``1`` and ``2``). Each vertical
    segment (gaps split traces) is paired with the horizontal segments that
    overlap it most, and the three are trimmed to their common span; they
    must have one sampling rate and sample grid. Groups without that are
    left out with a `StationSkippedWarning`.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms: a stream, or a `seis.Patch` or `seis.Spool` (anything
        `seis.spool()` reads). Gaps (masked samples) split traces.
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

    Raises
    ------
    ValueError
        If several channels of one patch have the codes of a component
        picked: the codes do not say which are of one instrument.

    Warns
    -----
    StationSkippedWarning
        For groups left out (no vertical and two horizontals at the same
        time, or components of different sampling rates or sample times).
    SuspectPickWarning
        For records longer than 300 s.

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
    lanes = _lanes.lanes(waveforms)
    found, skipped = _stations(lanes)
    _warn.warn_events(
        StationSkippedWarning,
        "left out: no vertical and two horizontals at the same time",
        skipped,
        noun="station(s)",
    )
    spans = [(group, lanes.common(group)) for group in found]
    _warn.warn_events(
        StationSkippedWarning,
        "left out: components of different sampling rates or sample times (bring "
        "them to common times first, patch.interpolate(time=...)), or no time they "
        "all share",
        [lanes.ids[group[0]] for group, span in spans if span is None],
        noun="station(s)",
    )
    used = [(group, *span) for group, span in spans if span is not None]
    long = [lanes.ids[g[0]] for g, _, n in used if n > _LONG_RECORD * lanes.rate[g[0]]]
    _warn.warn_events(
        SuspectPickWarning,
        f"longer than {_LONG_RECORD:g} s, each with one P and one S pick: cut windows "
        "around the events first",
        long,
        noun="record(s)",
    )

    def component(c: int) -> list[np.ndarray]:
        cut = [lanes.samples(g[c])[at[c] : at[c] + n] for g, at, n in used]
        return [np.ascontiguousarray(x, dtype=np.float64) for x in cut]

    r = _pick.ar_aic(
        *(component(c) for c in range(3)),
        lanes.rate[[g[0] for g, *_ in used]],
        **_given("ar_aic", params, "ar_aic"),
    )
    lane, index, hint = [], [], []
    for i, (group, first, _) in enumerate(used):
        for phase, k, c in (("P", r["p"][i], 0), ("S", r["s"][i], r["s_component"][i])):
            if k >= 0:
                lane.append(group[c])
                index.append(first[c] + k)
                hint.append(phase)
    return _table("ar_aic", lanes, lane, index, hint)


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
    arrays = _arrays.traces(data)
    index = np.ascontiguousarray(index, dtype=np.int64)
    trace = (
        np.zeros(len(index), dtype=np.int64)
        if trace is None
        else np.ascontiguousarray(trace, dtype=np.int64)
    )
    return _pick.refine(
        arrays,
        _arrays.rates(sampling_rate, len(arrays)),
        trace,
        index,
        **_window(window),
    )


@cite("maeda1985")
def refine(waveforms, picks: pd.DataFrame, *, window: Sequence[float] | None = None):
    r"""
    Refine pick times with the AIC onset (Maeda, 1985) of their traces.

    For each pick, its trace (see Notes) is cut to ``window = (before,
    after)`` seconds around it (``DEFAULTS["refine"]``: 1 s before, 0.5 s
    after), and the pick moves to the first sample after the minimum of
    the AIC function, which splits the window into a quieter and a louder
    part. Useful after any trigger, whose onset comes late.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The waveforms of the picks: a stream, or a `seis.Patch` or
        `seis.Spool` (anything `seis.spool()` reads). Gaps (masked samples)
        split traces.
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
        If ``picks`` lacks a required column, or several channels of one
        patch have the codes of a trace that holds a pick.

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
    that holds the pick's time (of overlapping traces, the first listed that
    holds the whole window without a missing sample), as `polarity()` finds it. Its
    component is the pick's own (the last letter of a three-letter
    channel code); a pick without one is refined on the first component
    holding it of those of its phase hint in `seis.waveform.CHANNELS`
    (P on Z; S on N, E, 1, then 2).
    """
    require_columns(picks, ("network", "station", "time"), "picks")
    out = picks.copy()
    around = DEFAULTS["refine"] | _window(window)
    rows, lanes, lane, index, missing = C.find_lanes(
        _lanes.lanes(waveforms),
        out,
        range(len(out)),
        C.components(out),
        (around["before"], around["after"]),
    )
    _warn.warn_events(
        PickSkippedWarning,
        "kept unchanged: no trace holds them",
        C.pick_labels(out.iloc[missing]),
        noun="pick(s)",
    )
    at = np.round(index).astype(np.int64)

    def onsets(data, rates, trace, picks):
        return {"index": _pick.refine(data, rates, trace, at[picks], **around)}

    new = lanes.at_picks(onsets, lane)["index"]
    ok = new >= 0
    times = np.atleast_1d(to_datetime64(out["time"])).copy()
    times[rows[ok]] = lanes.times(new[ok], lane[ok])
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
        measured) and ``status`` (`POLARITY_STATUS`, 0: measured, 5: undecidable
        with probabilities of 0.5, as the first motion is before the pick),
        int64 and float64.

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
    arrays = _arrays.traces(data)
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
        _arrays.rates(sampling_rate, len(arrays)),
        trace,
        index,
        uncertainty,
        _debug_input_addresses=_debug_input_addresses,
        **params,
    )
    return dict(r)


def _measured(p: C.Plan, chosen: np.ndarray, uncertainty, params: dict) -> dict:
    """The polarities of the ``chosen`` picks of a plan, with the time
    ``uncertainty`` of each of them (None: that of ``params``)."""

    def kernel(data, rates, trace, picks):
        own = None if uncertainty is None else uncertainty[picks]
        index = p.index[chosen[picks]]
        return _pick.polarity(data, rates, trace, index, own, **params)

    return p.lanes.at_picks(kernel, p.trace[chosen])


def _check_own_uncertainties(p: C.Plan, r: dict, params: dict) -> None:
    """
    One `PickUncertaintyWarning` when most measured picks (late ones
    included) are undecidable in spite of their time, and measuring those
    with their own time uncertainties again with the default uncertainty
    decides most of them.
    """
    status = np.asarray(r["status"])
    measured = (status == 0) | (status == C.LATE)
    undecidable = (status == 0) & (np.asarray(r["polarity"]) == 0)
    n_undecidable = int(undecidable.sum())
    if 2 * n_undecidable <= int(measured.sum()):
        return
    again = np.flatnonzero(undecidable & np.isfinite(p.uncertainty))
    if not len(again):
        return
    r2 = _measured(p, again, None, params)
    n_fixed = int((np.asarray(r2["polarity"]) != 0).sum())
    if 2 * n_fixed > n_undecidable:
        default = DEFAULTS["polarity"]["pick_uncertainty"]
        median = float(np.median(p.uncertainty[again]))
        _warn.warn(
            PickUncertaintyWarning,
            f"{n_undecidable} of {int(measured.sum())} measured picks are "
            f"undecidable, and {n_fixed} of the {len(again)} of them with their "
            f"own time uncertainties (median {median:g} s) would be decided "
            f"with {default:g} s: "
            "uncertainties that are not onset-time errors (such as a catalog's "
            "weight classes) spread the onset too wide; pass pick_uncertainty= "
            "to set every pick's. If the uncertainties are errors of the onset, "
            "leave them: the polarities cannot be told",
        )


@cite("pugh2016", "lomax2012")
def polarity(
    waveforms,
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
    waveforms : obspy.Stream, Patch or Spool
        The waveforms, measured as given (filter them first if needed): a
        stream, or a `seis.Patch` or `seis.Spool` (anything `seis.spool()`
        reads). Gaps (masked samples) split traces.
    picks : Catalog, EventTables or pandas.DataFrame
        The picks: a catalog (anything `seis.core.tables.to_tables()`
        reads: ObsPy, pydantic, `EventTables`) or a pick table (the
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
        them; their probabilities are still added). ``"undecidable"`` counts
        as none: such a pick always gets what is measured.

    Returns
    -------
    Catalog, EventTables or pandas.DataFrame
        The kind of ``picks``, with the polarities measured:
        ``"positive"``, ``"negative"`` or ``"undecidable"``. A pick table
        gets the columns ``p_up`` and ``p_down`` (the probabilities of an
        up and a down first motion; NaN where not measured and for
        ``"sign"``). In a catalog, and in a pick table of `EventTables`, the
        probabilities go in a comment of each pick, which replaces an
        earlier one: `POLARITY_COMMENT`, as in
        ``"seis.pick.polarity pugh: p_up=0.981234 p_down=0.018766"``
        (a ``"sign"`` polarity written over one removes it). Picks not
        measured are unchanged. ``picks`` itself is not changed.

    Raises
    ------
    ValueError
        If several channels of one patch have the codes of a trace that
        holds a pick.

    Warns
    -----
    PickSkippedWarning
        One per reason for the picks left unchanged: not P picks, no
        vertical trace of their station holding them, or a
        `POLARITY_STATUS` (a window outside the trace, non-finite samples,
        a negative or infinite pick uncertainty).
    PickUncertaintyWarning
        ``"pugh"`` with the picks' own uncertainties: most picks are
        undecidable, and most of these would be decided with
        ``DEFAULTS["polarity"]["pick_uncertainty"]`` (pass
        ``pick_uncertainty=`` to set every pick's, unless they are errors of
        the onset).
    SuspectPickWarning
        ``"pugh"``: picks after the first motion, whose polarity would be that of a
        later swing: in the 0.1 s before the onset is expected, or 10 pick
        uncertainties where that is longer, the record has a peak or trough
        farther than 6 noise standard deviations from the noise, and than 0.3
        of the next one. They are ``"undecidable"``, with probabilities of 0.5.
        Move them with `refine()` first. Picks still later are not noticed.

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
    them) and that holds the pick's time (of overlapping traces, the first
    listed that holds ``noise_window`` before and ``window`` after it without a
    missing sample). The method and its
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
    patch = seis.Patch.from_timeseries(
        x, start="2024-01-01", step=0.01, channel="XX.A..HHZ"
    )
    picks = pick.filterpicker(patch)
    picks = pick.polarity(patch, picks, overwrite=True)
    picks[["time", "polarity", "p_up", "p_down"]]
    ```
    """
    params = DEFAULTS["polarity"].collect(locals(), _POLARITY_KEYWORDS)
    _pick.check_params("polarity", **params)
    overwrite = DEFAULTS["polarity"]["overwrite"] if overwrite is None else overwrite
    if not isinstance(overwrite, (bool, np.bool_)):
        raise ValueError(f"overwrite must be True or False, not {overwrite!r}")
    rows = C.read_picks(picks)
    around = DEFAULTS["polarity"] | params
    p = C.plan(
        _lanes.lanes(waveforms), rows, (around["noise_window"], around["window"])
    )
    # A given pick_uncertainty replaces the picks' own (the binding fills
    # every pick with it when no per-pick values are given).
    own = None if pick_uncertainty is not None else p.uncertainty
    r = _measured(p, np.arange(len(p.trace)), own, params)
    method = params.get("method", DEFAULTS["polarity"]["method"])
    if method == "pugh" and own is not None:
        _check_own_uncertainties(p, r, params)
    res = C.results(rows.picks, p, r, POLARITY_STATUS, bool(overwrite), method)
    if rows.kind == "frame":
        return C.write_frame(picks, res)
    if rows.kind == "tables":
        assert rows.tables is not None
        return C.write_tables(rows.tables, res)
    return C.write_objects(picks, rows, res)
