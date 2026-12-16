"""
Alignment of a stream's traces: by picks (`align_picks()`) and by waveform
similarity (`align_similarity()`, in the Rust crate ``aseis-xcorr``).
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import obspy
import pandas as pd
from obspy import UTCDateTime
from obspy.core.util import AttribDict

from aseis._aseis import xcorr as _xcorr
from aseis.core import warnings as aw
from aseis.core.checks import require_columns
from aseis.core.params import Defaults
from aseis.core.select import phase_kind, phase_picks
from aseis.core.tables import conform, to_tables
from aseis.waveform._core import Stream, _derive
from aseis.waveform._warnings import UnalignedTraceWarning
from aseis.waveform._xcorr import _array_traces

#: Defaults of the keywords of `align_similarity()` and
#: `align_similarity_arrays()`.
ALIGNMENT_DEFAULTS = Defaults(_xcorr.ALIGN_DEFAULTS)

#: Meaning of the pair ``status`` codes of `align_similarity_arrays()` (0:
#: measured).
ALIGNMENT_STATUS = MappingProxyType(dict(_xcorr.ALIGN_STATUS))

#: Largest inputs of `align_similarity()`: ``max_traces``.
ALIGNMENT_LIMITS = MappingProxyType(dict(_xcorr.ALIGN_LIMITS))

#: Nanoseconds per second.
_NS = 1_000_000_000


def _listed(ids: list[str]) -> str:
    """Trace ids for a message: the first `aw.MAX_LISTED`, then a count."""
    more = len(ids) - aw.MAX_LISTED
    return ", ".join(ids[: aw.MAX_LISTED]) + (f" and {more} more" if more > 0 else "")


def _trace_list(stream) -> list[obspy.Trace]:
    if isinstance(stream, obspy.Trace):
        return [stream]
    return list(stream)


def _record(tr: obspy.Trace, shift_ns: int, name: str, entry: dict, stats: dict):
    """A copy of ``tr`` started ``shift_ns`` later, with ``stats.alignment``
    and a ``processing`` entry."""
    import aseis

    start = tr.stats.starttime
    out = _derive(
        tr,
        tr.data.copy(),
        starttime=UTCDateTime(ns=start.ns + shift_ns, precision=start.precision),
    )
    shift = shift_ns / _NS
    out.stats.alignment = AttribDict({"method": name, "shift": shift, **stats})
    arguments = sorted(
        f"{k}='{v}'" if isinstance(v, str) else f"{k}={v!r}"
        for k, v in {**entry, "shift": shift}.items()
    )
    out._internal_add_processing_info(
        f"aseis {aseis.__version__}: align_{name}({'::'.join(arguments)})"
    )
    return out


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


def align_picks(stream, picks, *, phase: str = "P", reference_time=None) -> Stream:
    """
    Align a stream's traces on their picks.

    Each trace is shifted in time, by its start time only (the samples
    are not touched), so that its pick of ``phase`` falls at
    ``reference_time``. With the default, `obspy.UTCDateTime` ``0``, a
    trace's times are then seconds from its pick: ``tr.times("timestamp")``,
    and ``st.trim(UTCDateTime(0) - 1, UTCDateTime(0) + 2)`` keeps 1 s before
    to 2 s after the picks. The input is not modified.

    Parameters
    ----------
    stream : obspy.Stream, obspy.Trace or sequence of obspy.Trace
        The traces, of any events and stations.
    picks : Catalog, EventTables or pandas.DataFrame
        Anything `aseis.core.tables.to_tables()` reads (the phase of a
        pick without a phase hint is taken from its arrival), or a pick
        table with at least the columns ``network``, ``station``,
        ``time`` and ``phase_hint`` (and ``location``, ``channel`` and
        ``event_id`` where known; the picks schema of
        `aseis.core.tables`, as `aseis.pick` returns).
    phase : str, default "P"
        ``"P"`` or ``"S"``: the picks of first arrivals of that kind
        (``P``, ``Pg``, ``Pn``, ... as in `aseis.core.select.phase_kind()`).
    reference_time : obspy.UTCDateTime, optional
        The time the picks are moved to; ``UTCDateTime(0)`` when not given.

    Returns
    -------
    Stream
        The traces that have a pick, shifted, in input order (copies,
        data included). Each has ``stats.alignment``, with ``method``
        ``"picks"``, ``shift`` (s, added to the start time), ``pick_id``
        and ``event_id``, and an entry in ``stats.processing``.

    Raises
    ------
    ValueError
        A phase other than P or S, or a pick table without the columns.

    Warns
    -----
    UnalignedTraceWarning
        One, counting the traces left out: without a pick of ``phase`` in
        their time span, or with picks of more than one event in it.

    Notes
    -----
    A trace takes the picks of its network and station whose time lies
    within the trace (first to last sample), with the pick's location and
    band and instrument codes (``HH`` of ``HHZ``) where the pick has them,
    so every component of an instrument takes its P pick. A pick on the
    trace's own channel is preferred; of the rest, the earliest. The picks
    must all belong to one event (their ``event_id``; a pick without one is
    an event of its own), else the trace is ambiguous and left out: cut a
    continuous trace into event windows first. The shift is exact, in
    whole nanoseconds, so traces keep their sample times relative to the
    pick.

    Examples
    --------
    Two traces of one station, the wavelet at 2.0 s and 3.5 s after their
    starts, picked there:

    ```python
    import numpy as np
    import obspy
    import pandas as pd

    import aseis
    import aseis.waveform as wf

    t = np.arange(1000) / 100.0
    st = aseis.Stream()
    picks = []
    for k, (start, at) in enumerate([("2024-01-01", 2.0), ("2024-02-01", 3.5)]):
        header = {"network": "XX", "station": "A", "channel": "HHZ",
                  "sampling_rate": 100.0, "starttime": obspy.UTCDateTime(start)}
        st += aseis.Trace(np.exp(-((t - at) * 10) ** 2), header=header)
        picks.append({"network": "XX", "station": "A", "phase_hint": "P",
                      "event_id": f"e{k}",
                      "time": pd.Timestamp(start) + pd.Timedelta(seconds=at)})
    aligned = wf.align_picks(st, pd.DataFrame(picks))
    print([tr.stats.starttime.timestamp for tr in aligned])  # [-2.0, -3.5]
    ```
    """
    if phase not in ("P", "S"):
        raise ValueError(f"phase must be 'P' or 'S', not {phase!r}")
    reference = (
        UTCDateTime(0) if reference_time is None else UTCDateTime(reference_time)
    )
    traces = _trace_list(stream)
    table = _pick_table(picks, phase)
    chosen, ambiguous = _match(traces, table)
    dropped = np.flatnonzero(chosen < 0)
    reasons = [
        f"{len(dropped) - len(ambiguous)} without a {phase} pick in their time span",
        f"{len(ambiguous)} with {phase} picks of more than one event",
    ]
    aw.warn_events(
        UnalignedTraceWarning,
        f"left out ({'; '.join(r for r in reasons if not r.startswith('0 '))})",
        [traces[k].id for k in dropped],
        noun="trace(s)",
        count=len(dropped),
    )
    out = []
    times = table["time"].to_numpy()
    entry = {"phase": phase, "reference_time": str(reference)}
    for k in np.flatnonzero(chosen >= 0):
        row = table.iloc[chosen[k]]
        stats = {"pick_id": row["resource_id"], "event_id": row["event_id"]}
        shift = reference.ns - int(times[chosen[k]])
        out.append(_record(traces[k], shift, "picks", entry, stats))
    return Stream(traces=out)


def align_similarity_arrays(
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
    Align traces given as arrays by waveform similarity.

    The method of `align_similarity()` on arrays, with the pairs and the
    dendrogram.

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
        Each trace's start time (s, on any common origin); 0 for all when
        not given.
    max_lag, linkage, min_cc : optional
        As for `align_similarity()`.

    Returns
    -------
    dict
        One numpy array per key. Per trace: ``shift`` (s, to add to the
        start time), ``cluster`` (int64, numbered from 0 in order of each
        cluster's first trace) and ``stack_cc``. Per pair ``(i, j)``,
        ``i < j``, in SciPy's condensed order (that of
        `scipy.spatial.distance.squareform`): ``cc`` (the peak correlation
        coefficient), ``lag`` (s, to add to the start of trace ``j`` to
        align it with trace ``i``, as measured before any shift) and
        ``status`` (`ALIGNMENT_STATUS`; ``cc`` and ``lag`` are NaN where
        it is not 0). ``linkage``: the dendrogram, a SciPy linkage matrix
        of ``n - 1`` rows on the distance ``1 - cc`` (2 for a pair not
        measured), for `scipy.cluster.hierarchy.dendrogram` and
        ``fcluster``.

    Raises
    ------
    ValueError
        Invalid parameters, sampling rates that differ, start times or
        samples that are not finite, or more than
        ``ALIGNMENT_LIMITS["max_traces"]`` traces.

    Examples
    --------
    ```python
    import numpy as np

    import aseis.waveform as wf

    t = np.arange(500) / 100.0
    arrivals = np.array([2.0, 2.13, 1.94])
    data = [np.exp(-((t - at) * 8) ** 2) for at in arrivals]
    out = wf.align_similarity_arrays(data, 100.0)
    print(np.round(arrivals + out["shift"], 3))  # [2.023 2.023 2.023]: the mean
    print(out["linkage"].shape)  # (2, 4)
    ```
    """
    params = ALIGNMENT_DEFAULTS.collect(locals(), tuple(ALIGNMENT_DEFAULTS))
    _xcorr.check_align_params(**params)
    arrays = _array_traces(data)
    rate = np.asarray(sampling_rate, dtype=np.float64)
    rate = np.full(len(arrays), float(rate)) if rate.ndim == 0 else rate
    start = np.zeros(len(arrays)) if starttime is None else starttime
    return _xcorr.align(
        arrays,
        rate,
        np.asarray(start, dtype=np.float64),
        _debug_input_addresses=_debug_input_addresses,
        **params,
    )


def align_similarity(
    stream,
    *,
    max_lag: float | None = None,
    linkage: str | None = None,
    min_cc: float | None = None,
) -> Stream:
    """
    Align a stream's traces by waveform similarity.

    Every pair of traces is cross-correlated, the traces are clustered by
    their correlation, and the clusters are aligned from the most similar
    pairs up, so that similar waveforms line up in time. Each trace is
    shifted by its start time only (the samples are not touched). The
    input is not modified.

    Parameters
    ----------
    stream : obspy.Stream, obspy.Trace or sequence of obspy.Trace
        The traces, of one sampling rate (any lengths), on one time axis:
        lags are measured between the traces as they lie in time, so put
        traces of different events on one axis first, e.g. with
        `align_picks()`. Measured as given: filter them first.
    max_lag : float, default 1.0
        Largest shift searched between two traces, either way (s), in
        whole samples from their relative position; the refined lag, which
        includes the traces' offset from whole samples, can exceed it by
        up to a sample. Each pair compares the part of the shorter trace
        that stays inside the other at every shift, so traces must overlap
        by more than ``2 * max_lag``.
    linkage : str, default "single"
        How clusters are joined: ``"single"`` (by their most similar
        pair), ``"complete"`` (least similar), ``"average"`` or
        ``"weighted"``, as `scipy.cluster.hierarchy.linkage`.
    min_cc : float, default 0.5
        Clusters join, and are aligned to each other, only at a distance
        ``1 - cc`` up to ``1 - min_cc``; above it they stay apart,
        unaligned to each other. Above -1 and at most 1.

    Returns
    -------
    Stream
        The traces shifted, in input order (copies, data included). Each
        has ``stats.alignment``, with ``method`` ``"similarity"``,
        ``shift`` (s, added to the start time; the shifts of a cluster
        average zero, a trace alone is not moved), ``cluster`` (numbered
        from 0 in order of each cluster's first trace) and ``stack_cc``
        (the correlation of the aligned trace with the mean of the other
        traces of its cluster, each scaled to unit root mean square and at
        its nearest whole sample; NaN for a trace alone), and an entry in
        ``stats.processing``.

    Raises
    ------
    ValueError
        Traces of different sampling rates, masked (gappy) or non-finite
        samples (both name the traces), invalid parameters, or more than
        ``ALIGNMENT_LIMITS["max_traces"]`` traces.

    See Also
    --------
    align_similarity_arrays : The same on arrays, with each pair's
        correlation and lag and the dendrogram (a SciPy linkage matrix).

    Notes
    -----
    Each pair's lag is the peak of their normalized cross-correlation,
    refined between samples as in `correlation_differential_times()`; a
    peak at ``max_lag``, no positive peak or too little overlap leaves the
    pair unmeasured (distance 2). Walking the dendrogram from its leaves,
    each merge of two clusters shifts the second by the lag of the most
    correlated pair of traces across them (for single linkage, the pair
    that made the merge), corrected for the shifts those traces already
    have. The method is that of Detex (Chambers), with subsample lags.
    Pairs run in parallel; the result does not depend on the number of
    threads.

    Examples
    --------
    ```python
    import numpy as np

    import aseis
    import aseis.waveform as wf

    t = np.arange(800) / 100.0
    st = aseis.Stream([
        aseis.Trace(np.exp(-((t - at) * 8) ** 2) * np.cos(25 * (t - at)),
                    header={"station": f"S{k}", "sampling_rate": 100.0})
        for k, at in enumerate([4.0, 4.12, 3.91])
    ])
    aligned = wf.align_similarity(st)
    print([round(tr.stats.alignment.shift, 3) for tr in aligned])
    ```
    """
    params = ALIGNMENT_DEFAULTS.collect(locals(), tuple(ALIGNMENT_DEFAULTS))
    _xcorr.check_align_params(**params)
    traces = _trace_list(stream)
    if not traces:
        return Stream()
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
    first = traces[0].stats.starttime.ns
    start = np.array([(tr.stats.starttime.ns - first) / _NS for tr in traces])
    data = [
        np.ascontiguousarray(np.ma.getdata(tr.data), dtype=np.float64) for tr in traces
    ]
    out = align_similarity_arrays(data, rates, start, **params)
    entry = {**ALIGNMENT_DEFAULTS, **params}
    return Stream(
        traces=[
            _record(
                tr,
                round(float(out["shift"][k]) * _NS),
                "similarity",
                entry,
                {
                    "cluster": int(out["cluster"][k]),
                    "stack_cc": float(out["stack_cc"][k]),
                },
            )
            for k, tr in enumerate(traces)
        ]
    )


__all__ = [
    "ALIGNMENT_DEFAULTS",
    "ALIGNMENT_LIMITS",
    "ALIGNMENT_STATUS",
    "align_picks",
    "align_similarity",
    "align_similarity_arrays",
]
