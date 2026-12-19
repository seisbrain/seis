"""
Clustering of a stream's traces by waveform similarity (`cluster()`, in
the Rust crate ``seis-xcorr``) and cutting of windows around a reference
time of each trace: a pick or a clustering (`trim_to()`).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from fractions import Fraction
from types import MappingProxyType

import numpy as np
import obspy
import pandas as pd
import xarray as xr
from obspy import UTCDateTime
from obspy.core.util import AttribDict

from seis._seis import xcorr as _xcorr
from seis.citations import cite
from seis.core import _warn
from seis.core._checks import require_columns
from seis.core._params import Defaults
from seis.core.select import phase_kind, phase_picks
from seis.core.tables import conform, to_tables
from seis.warnings import MissingWindowWarning
from seis.waveform._core import Stream, _derive
from seis.waveform._xcorr import _array_traces

CLUSTER_DEFAULTS = Defaults(_xcorr.CLUSTER_DEFAULTS)
"""Defaults of the keywords of `cluster()` and `cluster_arrays()`."""

CLUSTER_STATUS = MappingProxyType(dict(_xcorr.CLUSTER_STATUS))
"""
Meaning of the pair ``status`` codes of `cluster()` and
`cluster_arrays()` (0: measured).
"""

CLUSTER_LIMITS = MappingProxyType(dict(_xcorr.CLUSTER_LIMITS))
"""Largest inputs of `cluster()`: ``max_traces``."""

#: The columns of a linkage matrix (SciPy's order).
_LINKAGE_COLUMNS = ("cluster_1", "cluster_2", "distance", "count")

#: Nanoseconds per second.
_NS = 1_000_000_000


def _listed(ids: list[str]) -> str:
    """Trace ids for a message: the first `_warn.MAX_LISTED`, then a count."""
    more = len(ids) - _warn.MAX_LISTED
    return ", ".join(ids[: _warn.MAX_LISTED]) + (
        f" and {more} more" if more > 0 else ""
    )


def _trace_list(stream) -> list[obspy.Trace]:
    if isinstance(stream, obspy.Trace):
        return [stream]
    return list(stream)


def _origin_ns(tr: obspy.Trace) -> int:
    """The time origin of a trace for `cluster()`: the reference time of
    the window `trim_to()` cut, else the start time."""
    window = tr.stats.get("window")
    if isinstance(window, Mapping) and "reference_time" in window:
        return UTCDateTime(window["reference_time"]).ns
    return tr.stats.starttime.ns


@cite("harris2006", "virtanen2020", "schaff2004", "cespedes1995")
def cluster_arrays(
    data,
    sampling_rate,
    starttime=None,
    *,
    max_lag: float | None = None,
    linkage: str | None = None,
    min_cc: float | None = None,
    _debug_input_addresses: bool = False,
) -> dict:
    """
    Cluster traces given as arrays by waveform similarity.

    The method of `cluster()` on arrays.

    Parameters
    ----------
    data : numpy.ndarray or sequence of numpy.ndarray
        The traces: a 2-D array (one trace per row) or a sequence of 1-D
        arrays of any lengths (a 1-D array is one trace). float64 arrays
        are read without a copy; masked samples become NaN, refused.
    sampling_rate : float or array_like
        Samples per second, one for all traces or one per trace (all
        equal).
    starttime : array_like of float, optional
        Each trace's start time (s, on any common origin): lags are
        measured between the traces as they lie on it. 0 for all when not
        given.
    max_lag, linkage, min_cc : optional
        As for `cluster()`.

    Returns
    -------
    dict
        One numpy array per key. Per trace: ``cluster`` (int64, numbered
        from 0 in order of each cluster's first trace), ``shift`` (s, to
        add to the start time to line the trace up with the others of its
        cluster; the shifts of a cluster average zero) and ``stack_cc``.
        Per pair ``(i, j)``, ``i < j``, in SciPy's condensed order (that
        of `scipy.spatial.distance.squareform`): ``cc`` (the peak
        correlation coefficient), ``lag`` (s, the delay of trace ``j``
        behind trace ``i``, positive when ``j`` arrives later, the sign of
        `correlation_differential_times()`) and ``status``
        (`CLUSTER_STATUS`; ``cc`` and ``lag`` are NaN where it is not 0).
        ``linkage``: the dendrogram, a SciPy linkage matrix of ``n - 1``
        rows on the distance ``1 - cc`` (2 for a pair not measured), for
        `scipy.cluster.hierarchy.dendrogram` and ``fcluster``.

    Raises
    ------
    ValueError
        Invalid parameters, sampling rates that differ, start times or
        samples that are not finite, or more than
        ``CLUSTER_LIMITS["max_traces"]`` traces.

    Notes
    -----
    The dendrogram is built on the distance $d_{ij} = 1 - c_{ij}$ of the
    peak coefficient $c_{ij}$ of traces $i$ and $j$ (2 for a pair not
    measured), as in `cluster()`.

    Examples
    --------
    ```python
    import numpy as np

    import seis.waveform as wf

    t = np.arange(500) / 100.0
    arrivals = np.array([2.0, 2.13, 1.94])
    data = [np.exp(-((t - at) * 8) ** 2) for at in arrivals]
    out = wf.cluster_arrays(data, 100.0)
    print(np.round(arrivals + out["shift"], 3))  # [2.023 2.023 2.023]: the mean
    print(out["linkage"].shape)  # (2, 4)
    ```
    """
    params = CLUSTER_DEFAULTS.collect(locals(), tuple(CLUSTER_DEFAULTS))
    _xcorr.check_cluster_params(**params)
    arrays = _array_traces(data)
    rate = np.asarray(sampling_rate, dtype=np.float64)
    rate = np.full(len(arrays), float(rate)) if rate.ndim == 0 else rate
    start = np.zeros(len(arrays)) if starttime is None else starttime
    return _xcorr.cluster(
        arrays,
        rate,
        np.asarray(start, dtype=np.float64),
        _debug_input_addresses=_debug_input_addresses,
        **params,
    )


def _square(values: np.ndarray, n: int, diagonal, sign: int = 1) -> np.ndarray:
    """The ``n`` by ``n`` matrix of condensed pair ``values``: ``(i, j)``
    above the diagonal, ``sign`` times it below."""
    out = np.empty((n, n), dtype=values.dtype)
    upper = np.triu_indices(n, 1)
    out[upper] = values
    out[upper[::-1]] = sign * values
    np.fill_diagonal(out, diagonal)
    return out


@cite("harris2006", "virtanen2020", "schaff2004", "cespedes1995")
def cluster(
    stream,
    *,
    max_lag: float | None = None,
    linkage: str | None = None,
    min_cc: float | None = None,
) -> xr.Dataset:
    r"""
    Cluster a stream's traces by waveform similarity.

    Every pair of traces is cross-correlated, the traces are clustered by
    their correlation (a dendrogram), and the dendrogram is walked from the
    most similar pairs up to find the shift that lines each trace up with
    the others of its cluster. Nothing is cut or moved: `trim_to()` cuts
    the lined-up windows.

    Parameters
    ----------
    stream : obspy.Stream, obspy.Trace or sequence of obspy.Trace
        The traces, of one sampling rate (any lengths). Each trace's times
        count from its origin: the reference time of the window
        `trim_to()` cut (``stats.window.reference_time``, the pick, say),
        else its start time; so windows of different events, cut around
        their picks, are compared pick to pick. Measured as given: filter
        them first.
    max_lag : float, default 1.0
        Largest lag searched between two traces, either way (s), in whole
        samples from their relative position; the refined lag, which
        includes the traces' offset from whole samples, can exceed it by
        up to a sample. Each pair compares the part of the shorter trace
        that stays inside the other at every lag, so traces must overlap
        by more than ``2 * max_lag``.
    linkage : str, default "single"
        How clusters are joined: ``"single"`` (by their most similar
        pair), ``"complete"`` (least similar), ``"average"`` or
        ``"weighted"``, as `scipy.cluster.hierarchy.linkage`.
    min_cc : float, default 0.5
        Clusters join, and are lined up with each other, only at a
        distance ``1 - cc`` up to ``1 - min_cc`` (a correlation of at
        least ``min_cc``); above it they stay apart. Above -1 and at
        most 1.

    Returns
    -------
    xarray.Dataset
        Dimensions ``trace`` (the traces, in input order), ``other`` (the
        same traces, the second of a pair), ``step`` (the ``n - 1``
        dendrogram merges, in order) and ``entry`` (the 4 columns of a
        linkage matrix). (No name is that of a `xarray.Dataset` method, so
        ``ds.<name>`` reaches each.)

        - Coordinates: ``trace`` and ``other`` (positions 0 to ``n - 1``,
          which keep duplicate traces apart), ``seed_id`` and
          ``starttime`` (datetime64[ns]) on ``trace``; ``entry``:
          ``cluster_1``, ``cluster_2``, ``distance``, ``count``.
        - ``cc``, ``lag``, ``status`` (``trace``, ``other``): each pair's
          peak correlation coefficient, its lag (s, the delay of trace
          ``other`` behind trace ``trace``, positive when ``other`` arrives
          later, the sign of `correlation_differential_times()`; ``lag`` is
          antisymmetric) and its status (`CLUSTER_STATUS`; ``cc`` and
          ``lag`` are NaN where it is not 0). The diagonal is 1, 0 and 0.
        - ``linkage`` (``step``, ``entry``): the dendrogram, a SciPy
          linkage matrix on the distance ``1 - cc`` (2 for a pair not
          measured): ``scipy.cluster.hierarchy.dendrogram(ds.linkage.values)``.
        - ``cluster`` (``trace``): the subtrees joined at a distance up to
          ``1 - min_cc``, numbered from 0 in order of each cluster's first
          trace (a trace alone is a cluster).
        - ``time_shift`` (``trace``, s): the time to add to the trace's
          times to line it up with the others of its cluster, from the
          dendrogram walk, between samples; the shifts of a cluster
          average zero, a trace alone has 0.
        - ``stack_cc`` (``trace``): the correlation of the lined-up trace
          with the mean of the other traces of its cluster, each scaled to
          unit root mean square and at its nearest whole sample; NaN for a
          trace alone.
        - ``reference_time`` (``trace``, datetime64[ns]): the trace's
          origin minus its ``time_shift``, the time `trim_to()` cuts around: the
          same moment of the waveform in every trace of a cluster.
        - Attributes: ``max_lag``, ``linkage`` (the method's name),
          ``min_cc`` and ``sampling_rate``.

        It saves to netCDF 4 (``ds.to_netcdf(path, engine="h5netcdf")``,
        with ``seis[io]``); netCDF 3 cannot hold nanosecond times.

    Raises
    ------
    ValueError
        Traces of different sampling rates, masked (gappy) or non-finite
        samples (both name the traces), invalid parameters, or more than
        ``CLUSTER_LIMITS["max_traces"]`` traces.

    See Also
    --------
    cluster_arrays : The same on arrays.
    trim_to : Cut windows around ``reference_time``.

    Notes
    -----
    Each pair's lag is the peak of their normalized cross-correlation,
    refined between samples as in `correlation_differential_times()`; a
    peak at ``max_lag``, no positive peak or too little overlap leaves the
    pair unmeasured (distance 2). Walking the dendrogram from its leaves,
    each merge of two clusters shifts every trace of the second by the same
    amount, so that the most correlated pair of traces across them (for
    single linkage, the pair that made the merge), $p$ of the first and $q$
    of the second, ends with $s_q - s_p = -\tau_{pq}$, the delay of $q$
    behind $p$ taken out ($s$ the ``time_shift``): a later trace moves
    earlier. The method is that of Detex (Chambers), with sub-sample lags.
    Pairs run in parallel; the result does not depend on the number of
    threads.

    The distance of traces $i$ and $j$ is $d_{ij} = 1 - c_{ij}$, with
    $c_{ij}$ their peak coefficient (2 for a pair not measured). Joining
    clusters $I$ and $J$ (of $n_I$ and $n_J$ traces) sets the distance of
    the new cluster to any other cluster $K$ to

    $$
    \min(d_{IK}, d_{JK}), \quad
    \max(d_{IK}, d_{JK}), \quad
    \frac{n_I d_{IK} + n_J d_{JK}}{n_I + n_J} \quad \text{or} \quad
    \frac{d_{IK} + d_{JK}}{2}
    $$

    for ``"single"``, ``"complete"``, ``"average"`` and ``"weighted"``
    linkage (SciPy's `scipy.cluster.hierarchy.linkage`); the clusters are
    the subtrees joined at $d \le 1 - c_{\min}$ (``min_cc``).

    Examples
    --------
    ```python
    import numpy as np
    from scipy.cluster.hierarchy import dendrogram

    import seis
    import seis.waveform as wf

    t = np.arange(800) / 100.0
    st = seis.Stream([
        seis.Trace(np.exp(-((t - at) * 8) ** 2) * np.cos(25 * (t - at)),
                    header={"station": f"S{k}", "sampling_rate": 100.0})
        for k, at in enumerate([4.0, 4.12, 3.91])
    ])
    clusters = wf.cluster(st)
    print(clusters.time_shift.values.round(3))  # [ 0.01 -0.11  0.1 ]
    tree = dendrogram(clusters.linkage.values, no_plot=True)
    ```
    """
    params = CLUSTER_DEFAULTS.collect(locals(), tuple(CLUSTER_DEFAULTS))
    _xcorr.check_cluster_params(**params)
    traces = _trace_list(stream)
    rates = np.array([tr.stats.sampling_rate for tr in traces], dtype=np.float64)
    other = [tr.id for tr, r in zip(traces, rates, strict=True) if r != rates[0]]
    if other:
        raise ValueError(
            f"the traces must share one sampling rate: {traces[0].id} has "
            f"{rates[0]} Hz, other rates in {_listed(other)}"
        )
    bad = [
        tr.id
        for tr in traces
        if np.ma.is_masked(tr.data) or not np.isfinite(np.ma.getdata(tr.data)).all()
    ]
    if bad:
        raise ValueError(
            f"masked (gaps) or non-finite samples in {_listed(bad)}; split, fill "
            "or remove them first"
        )
    n = len(traces)
    starts = np.array([tr.stats.starttime.ns for tr in traces], dtype=np.int64)
    origins = np.array([_origin_ns(tr) for tr in traces], dtype=np.int64)
    data = [
        np.ascontiguousarray(np.ma.getdata(tr.data), dtype=np.float64) for tr in traces
    ]
    out = cluster_arrays(data, rates, (starts - origins) / _NS, **params)
    shift_ns = np.round(out["shift"] * _NS).astype(np.int64)
    used = {**CLUSTER_DEFAULTS, **params}
    pair = ("trace", "other")
    return xr.Dataset(
        {
            "cc": (pair, _square(out["cc"], n, 1.0)),
            "lag": (pair, _square(out["lag"], n, 0.0, sign=-1)),
            "status": (pair, _square(out["status"], n, 0)),
            "linkage": (("step", "entry"), out["linkage"]),
            "cluster": ("trace", out["cluster"]),
            "time_shift": ("trace", out["shift"]),
            "stack_cc": ("trace", out["stack_cc"]),
            "reference_time": ("trace", (origins - shift_ns).astype("datetime64[ns]")),
        },
        coords={
            "trace": np.arange(n),
            "other": np.arange(n),
            "seed_id": ("trace", np.array([tr.id for tr in traces], dtype=object)),
            "starttime": ("trace", starts.astype("datetime64[ns]")),
            "step": np.arange(len(out["linkage"])),
            "entry": list(_LINKAGE_COLUMNS),
        },
        attrs={
            "max_lag": used["max_lag"],
            "linkage": used["linkage"],
            "min_cc": used["min_cc"],
            "sampling_rate": float(rates[0]) if n else math.nan,
        },
    )


def _pick_table(picks, phase: str) -> pd.DataFrame:
    """The picks of ``phase`` with a time: network, station, location,
    channel, time (ns), event_id and resource_id."""
    if isinstance(picks, pd.DataFrame):
        require_columns(picks, ("network", "station", "time", "phase_hint"), "picks")
        table = conform(picks, "picks")
        table = table[phase_kind(table["phase_hint"]) == phase]
    else:
        table = phase_picks(
            to_tables(picks, need_origin=False), (phase,), arrivals=False
        )
    table = table[table["time"].notna()]
    cols = ["network", "station", "location", "channel", "event_id", "resource_id"]
    out = pd.DataFrame(
        {c: table[c].fillna("").astype(str).to_numpy(dtype=object) for c in cols}
    )
    out["time"] = table["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    out["p"] = np.arange(len(out))
    return out


def _match(traces: list[obspy.Trace], picks: pd.DataFrame):
    """The pick of each trace (a row of ``picks``, or -1) and the traces
    with picks of several events."""
    order = picks.sort_values("time", kind="stable")
    groups = {
        key: (g["time"].to_numpy(), g["p"].to_numpy())
        for key, g in order.groupby(["network", "station"], sort=False)
    }
    loc = picks["location"].to_numpy(dtype=object)
    cha = picks["channel"].to_numpy(dtype=object)
    event = picks["event_id"].to_numpy(dtype=object)
    none = (np.zeros(0, np.int64), np.zeros(0, np.int64))
    chosen = np.full(len(traces), -1, dtype=np.int64)
    ambiguous = []
    for k, tr in enumerate(traces):
        s = tr.stats
        times, rows = groups.get((s.network, s.station), none)
        lo = np.searchsorted(times, s.starttime.ns, side="left")
        hi = np.searchsorted(times, s.endtime.ns, side="right")
        # In time order (table order on ties).
        found = [
            p
            for p in rows[lo:hi]
            if (not loc[p] or loc[p] == s.location)
            and (len(cha[p]) < 2 or cha[p][:2] == s.channel[:2])
        ]
        if len({event[p] or f"#{p}" for p in found}) > 1:
            ambiguous.append(k)
        elif found:
            exact = [p for p in found if loc[p] == s.location and cha[p] == s.channel]
            chosen[k] = (exact or found)[0]
    return chosen, ambiguous


def _check_clustering(traces: list[obspy.Trace], ds: xr.Dataset) -> None:
    """``ValueError`` unless ``ds`` is a clustering of ``traces``: its
    per-trace variables on ``trace``, as many traces, with the same ids,
    start times and sampling rate, in the same order, and valid reference
    times and shifts."""
    needed = ("reference_time", "time_shift", "cluster", "seed_id", "starttime")
    missing = [name for name in needed if name not in ds.variables]
    if missing:
        raise ValueError(
            f"references is not a wf.cluster Dataset: no {', '.join(missing)}"
        )
    wrong = [name for name in needed if ds[name].dims != ("trace",)]
    if wrong:
        raise ValueError(
            f"references is not a wf.cluster Dataset: {', '.join(wrong)} not on "
            "the dimension trace alone"
        )
    if len(traces) != ds.sizes["trace"]:
        raise ValueError(
            f"the stream has {len(traces)} traces but the clustering "
            f"{ds.sizes['trace']}: pass the stream that was clustered"
        )
    ids = ds["seed_id"].values
    starts = ds["starttime"].values.astype("datetime64[ns]").astype(np.int64)
    rate = ds.attrs.get("sampling_rate")
    for k, tr in enumerate(traces):
        if tr.id != ids[k] or tr.stats.starttime.ns != starts[k]:
            raise ValueError(
                f"trace {k} is {tr.id} starting {tr.stats.starttime}, but the "
                f"clustering's trace {k} is {ids[k]} starting "
                f"{UTCDateTime(ns=int(starts[k]))}: pass the stream that was "
                "clustered"
            )
        if tr.stats.sampling_rate != rate:
            raise ValueError(
                f"trace {k} ({tr.id}) has {tr.stats.sampling_rate} Hz but the "
                f"clustering {rate} Hz: pass the stream that was clustered"
            )
    if np.isnat(ds["reference_time"].values).any():
        raise ValueError("the clustering has reference times that are not times")
    if not np.isfinite(ds["time_shift"].values).all():
        raise ValueError("the clustering has time shifts that are not finite")


def _window(
    tr: obspy.Trace, ref_ns: int, pre_ns: int, post_ns: int, info: dict
) -> obspy.Trace | None:
    """``tr`` cut to the samples from the one nearest ``ref - pre`` (a tie
    to the later), as many as ``(pre + post) * rate`` rounded half up, plus
    one; None when they are not all in the trace. Exact: times in
    nanoseconds, positions as fractions."""
    import seis

    rate = Fraction(tr.stats.sampling_rate)
    start_ns = tr.stats.starttime.ns
    count = math.floor(Fraction(pre_ns + post_ns, _NS) * rate + Fraction(1, 2)) + 1
    x = Fraction(ref_ns - pre_ns - start_ns, _NS) * rate
    first = math.floor(x + Fraction(1, 2))
    if first < 0 or first + count > len(tr.data):
        return None
    begin = UTCDateTime(
        ns=start_ns + round(first * _NS / rate), precision=tr.stats.starttime.precision
    )
    reference = UTCDateTime(ns=ref_ns)
    pre, post = pre_ns / _NS, post_ns / _NS
    window = {
        "reference_time": reference,
        "pre": pre,
        "post": post,
        "offset": float((first - x) / rate),
        **info,
    }
    data = tr.data[first : first + count].copy()
    out = _derive(tr, data, starttime=begin, window=AttribDict(window))
    arguments = sorted(
        f"{k}='{v}'" if isinstance(v, str) else f"{k}={v!r}"
        for k, v in {
            "pre": pre,
            "post": post,
            "reference_time": str(reference),
            **info,
        }.items()
    )
    out._internal_add_processing_info(
        f"seis {seis.__version__}: trim_to({'::'.join(arguments)})"
    )
    return out


def trim_to(
    stream,
    references,
    *,
    pre: float,
    post: float,
    phase: str | None = None,
) -> Stream:
    """
    Cut each trace to a window around its reference time.

    Each trace gets one reference time, from its pick or from a
    clustering, and is cut to the samples from ``reference - pre`` to
    ``reference + post``. Times stay true: start times remain the real
    UTC times of the samples, nothing is re-timed. The input is not
    modified.

    Parameters
    ----------
    stream : obspy.Stream, obspy.Trace or sequence of obspy.Trace
        The traces.
    references : Catalog, EventTables, pandas.DataFrame or xarray.Dataset
        Where each trace's reference time comes from:

        - picks: anything `seis.core.tables.to_tables()` reads (the phase
          of a pick without a phase hint is taken from its arrival), or a
          pick table with at least the columns ``network``, ``station``,
          ``time`` and ``phase_hint`` (and ``location``, ``channel`` and
          ``event_id`` where known; the picks schema of
          `seis.core.tables`, as `seis.pick` returns). The reference is
          the trace's pick of ``phase`` (see Notes).
        - a `cluster()` Dataset of this stream (the same traces, ids and
          start times, in order): the reference is its ``reference_time``,
          the trace's origin minus its ``time_shift``, so the windows of a cluster
          hold the same part of the waveform. A trace of a cluster of one
          (alone below ``min_cc``) keeps its origin.
    pre : float
        Seconds before the reference time.
    post : float
        Seconds after the reference time; ``pre + post`` must not be
        negative.
    phase : str, default "P"
        For picks only: ``"P"`` or ``"S"``, the picks of first arrivals of
        that kind (``P``, ``Pg``, ``Pn``, ... as in
        `seis.core.select.phase_kind()`).

    Returns
    -------
    Stream
        The windows, in input order, each of ``floor((pre + post) *
        sampling_rate + 0.5) + 1`` samples (copies). Each trace has
        ``stats.window``: ``reference_time``, ``pre``, ``post`` and
        ``offset`` (s, the window's start minus ``reference - pre``: the
        rounding to the sample grid, within half a sample), with
        ``pick_id`` and ``event_id`` for picks or ``cluster`` and
        ``shift`` for a clustering, and entries in ``stats.processing``.

    Raises
    ------
    TypeError
        ``phase`` with a clustering.
    ValueError
        A phase other than P or S, a pick table without the columns, a
        clustering of other traces (or not a clustering), a sampling rate
        that is not positive, or ``pre``/``post`` not finite or summing to
        less than 0.

    Warns
    -----
    MissingWindowWarning
        One, counting the traces left out: without a pick of ``phase`` in
        their time span, with picks of more than one event in it, or with
        a window that is not all inside the trace.

    Notes
    -----
    The window starts at the sample nearest ``reference - pre`` (a tie
    goes to the later one), so its start is within half a sample of the
    time asked for (``stats.window.offset`` is the difference) and its end
    within a sample of ``reference + post``; every window of a call at one
    sampling rate has the same number of samples. Times are taken to the
    nanosecond (``pre`` and ``post`` too), so the rounding is exact.
    Windows are not padded: a trace whose window would reach beyond its
    data is left out (and counted in the warning).

    A trace takes the picks of its network and station whose time lies
    within the trace (first to last sample), with the pick's location and
    band and instrument codes (``HH`` of ``HHZ``) where the pick has them,
    so every component of an instrument takes its P pick. A pick on the
    trace's own channel is preferred; of the rest, the earliest. The picks
    must all belong to one event (their ``event_id``; a pick without one is
    an event of its own), else the trace is ambiguous and left out.

    Examples
    --------
    Two traces of one station, the wavelet at 2.0 s and 3.5 s after their
    starts, picked there:

    ```python
    import numpy as np
    import obspy
    import pandas as pd

    import seis
    import seis.waveform as wf

    t = np.arange(1000) / 100.0
    st = seis.Stream()
    picks = []
    for k, (start, at) in enumerate([("2024-01-01", 2.0), ("2024-02-01", 3.5)]):
        header = {"network": "XX", "station": "A", "channel": "HHZ",
                  "sampling_rate": 100.0, "starttime": obspy.UTCDateTime(start)}
        st += seis.Trace(np.exp(-((t - at) * 10) ** 2), header=header)
        picks.append({"network": "XX", "station": "A", "phase_hint": "P",
                      "event_id": f"e{k}",
                      "time": pd.Timestamp(start) + pd.Timedelta(seconds=at)})
    windows = wf.trim_to(st, pd.DataFrame(picks), pre=1.0, post=2.0)
    print([len(tr) for tr in windows])  # [301, 301]
    print(windows[1].stats.starttime)  # 2024-02-01T00:00:02.500000Z
    ```
    """
    for name, value in (("pre", pre), ("post", post)):
        real = isinstance(value, numbers.Real) and not isinstance(value, bool)
        if not (real and math.isfinite(value)):
            raise ValueError(f"{name} must be a finite number (s), not {value!r}")
    if pre + post < 0:
        raise ValueError(f"pre + post must not be negative, not {pre + post}")
    pre_ns, post_ns = round(float(pre) * _NS), round(float(post) * _NS)
    traces = _trace_list(stream)
    bad = [
        tr.id
        for tr in traces
        if not (math.isfinite(tr.stats.sampling_rate) and tr.stats.sampling_rate > 0)
    ]
    if bad:
        raise ValueError(
            f"sampling rates must be positive and finite: not in {_listed(bad)}"
        )
    reasons: list[str] = []
    windows: list[obspy.Trace | None] = [None] * len(traces)
    if isinstance(references, xr.Dataset):
        if phase is not None:
            raise TypeError(
                "trim_to: phase applies to picks, not to a wf.cluster Dataset"
            )
        _check_clustering(traces, references)
        ref = references["reference_time"].values.astype("datetime64[ns]")
        shift = references["time_shift"].values
        labels = references["cluster"].values
        for k, tr in enumerate(traces):
            info = {"cluster": int(labels[k]), "shift": float(shift[k])}
            ref_ns = int(ref[k].astype(np.int64))
            windows[k] = _window(tr, ref_ns, pre_ns, post_ns, info)
        unreferenced: set[int] = set()
    else:
        phase = "P" if phase is None else phase
        if phase not in ("P", "S"):
            raise ValueError(f"phase must be 'P' or 'S', not {phase!r}")
        table = _pick_table(references, phase)
        chosen, ambiguous = _match(traces, table)
        times = table["time"].to_numpy()
        for k in np.flatnonzero(chosen >= 0):
            row = table.iloc[chosen[k]]
            info = {"pick_id": row["resource_id"], "event_id": row["event_id"]}
            ref_ns = int(times[chosen[k]])
            windows[k] = _window(traces[k], ref_ns, pre_ns, post_ns, info)
        missing = int(np.sum(chosen < 0)) - len(ambiguous)
        reasons += [
            f"{missing} without a {phase} pick in their time span",
            f"{len(ambiguous)} with {phase} picks of more than one event",
        ]
        unreferenced = set(np.flatnonzero(chosen < 0).tolist())
    outside = [k for k, w in enumerate(windows) if w is None and k not in unreferenced]
    reasons.append(f"{len(outside)} with a window beyond their data")
    dropped = [k for k, w in enumerate(windows) if w is None]
    _warn.warn_events(
        MissingWindowWarning,
        f"left out ({'; '.join(r for r in reasons if not r.startswith('0 '))})",
        [traces[k].id for k in dropped],
        noun="trace(s)",
        count=len(dropped),
    )
    return Stream(traces=[w for w in windows if w is not None])


__all__ = [
    "CLUSTER_DEFAULTS",
    "CLUSTER_LIMITS",
    "CLUSTER_STATUS",
    "cluster",
    "cluster_arrays",
    "trim_to",
]
