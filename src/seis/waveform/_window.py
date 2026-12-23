"""
Clustering of waveforms by similarity (`cluster()`, in the Rust crate
``seis-xcorr``) and cutting of windows around a reference time of each
trace: a pick or a clustering (`trim_to()`).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd

from seis._patch import Patch, Spool, get_coord
from seis._patch._convert import WINDOW
from seis._seis import patch as _patch
from seis._seis import xcorr as _xcorr
from seis.citations import cite
from seis.core import _lanes, _warn
from seis.core._checks import require_columns
from seis.core.select import _keep, phase_kind, phase_picks, timed_picks
from seis.core.tables import conform, to_tables
from seis.warnings import MissingWaveformWarning

#: Nanoseconds per second.
_NS = 1_000_000_000


@dataclass(frozen=True, eq=False)
class Clusters:
    """
    The clusters of waveforms that `cluster()` found.

    Parameters
    ----------
    traces : pandas.DataFrame
        A row for each trace, in input order: its ``seed_id``, ``starttime`` and
        ``patch`` (the place of its patch in ``seis.spool(waveforms)``), and

        - ``cluster``, numbered from 0 in the order of the first trace of each. A
          trace that is like no other is a cluster by itself.
        - ``time_shift``: the time (s) to add to the trace's times to line it up with
          the others of its cluster. The mean of a cluster is 0.
        - ``stack_cc``: the correlation of the lined-up trace with the mean of the
          others of its cluster; NaN for a trace alone.
        - ``reference_time``: the same moment of the waveform in every trace of a
          cluster, around which `trim_to()` cuts.
    pairs : Patch
        The highest correlation of each pair of traces, with the dimensions
        ``trace`` and ``other`` (rows of ``traces``). Its coordinate ``lag`` (s) is
        the delay of ``other`` behind ``trace``. Both are NaN for a pair that could
        not be measured: with too little overlap, or without a positive highest
        correlation within ``max_lag``. The attrs have the options of `cluster()`.
    linkage : numpy.ndarray
        The dendrogram, a SciPy linkage matrix on the distance ``1 - cc`` (2 for a
        pair that was not measured).
    """

    traces: pd.DataFrame
    pairs: Patch
    linkage: np.ndarray


def _listed(ids: list[str]) -> str:
    """Trace ids for a message: the first `_warn.MAX_LISTED`, then a count."""
    more = len(ids) - _warn.MAX_LISTED
    return ", ".join(ids[: _warn.MAX_LISTED]) + (
        f" and {more} more" if more > 0 else ""
    )


def _origins(lanes: _lanes.Lanes) -> np.ndarray:
    """The time origin (ns) of each lane for `cluster()`: the
    ``reference_time`` of the window `trim_to()` cut, else the start."""
    times = lanes.coordinate("reference_time")
    out = lanes.start.copy()
    for k, time in enumerate(times):
        if time is None:
            continue
        if not isinstance(time, np.datetime64) or np.isnat(time):
            raise ValueError(f"the reference_time of {lanes.ids[k]} is no time: {time}")
        out[k] = time.astype("datetime64[ns]").astype(np.int64)
    return out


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
    waveforms,
    *,
    max_lag: float = 1.0,
    linkage: str = "single",
    min_cc: float = 0.5,
) -> Clusters:
    """
    Cluster waveforms by similarity, and find what lines them up.

    Every two traces are correlated and the most similar ones joined first, as in
    Detex. Nothing is cut or moved: `trim_to()` cuts the lined-up windows.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The traces, of one sampling rate, such as the windows of `trim_to()`:
        anything that `seis.spool()` reads. They are compared as they are, so filter
        them first. The windows of `trim_to()` are compared pick to pick, other
        traces from their first samples.
    max_lag : float, default 1.0
        Longest delay (s) that is looked for between two traces, either way. So much
        at each end of a trace is not compared: take it short for short windows.
    linkage : str, default "single"
        How clusters are joined: by their most similar pair (``"single"``), the least
        similar one (``"complete"``), or the mean of the pairs (``"average"``) or of
        the clusters that were joined (``"weighted"``).
    min_cc : float, default 0.5
        Lowest correlation with which clusters are joined.

    Returns
    -------
    Clusters
        ``traces``, a table with each trace's cluster and time shift; ``pairs``, the
        correlation and lag of each pair; and ``linkage``, the dendrogram.

    Examples
    --------
    ```python
    import numpy as np

    import seis
    import seis.waveform as wf

    t = np.arange(800) / 100.0
    patch = seis.Patch.from_timeseries(
        [np.exp(-((t - at) * 8) ** 2) * np.cos(25 * (t - at))
         for at in (4.0, 4.12, 3.91)],
        start="2024-01-01", step=0.01, channel=[f"XX.S{k}..HHZ" for k in range(3)],
    )
    clusters = wf.cluster(patch)
    print(clusters.traces.time_shift.round(3).tolist())  # [0.01, -0.11, 0.1]
    ```

    More in the [guide](../user-guide/xcorr.qmd#cluster-similar-waveforms).
    """
    params = dict(max_lag=max_lag, linkage=linkage, min_cc=min_cc)
    _xcorr.check_cluster_params(**params)
    lanes = _lanes.lanes(waveforms)
    ids, rates, n = lanes.ids, _lanes.equal_rates(lanes.rate), len(lanes)
    other = [ids[k] for k in np.flatnonzero(rates != rates[:1])]
    if other:
        raise ValueError(
            f"the traces must share one sampling rate: {ids[0]} has "
            f"{rates[0]} Hz, other rates in {_listed(other)}"
        )
    data = list(lanes.data)
    bad = [ids[k] for k in range(n) if not np.isfinite(data[k]).all()]
    if bad:
        raise ValueError(
            f"non-finite samples in {_listed(bad)}; fill or remove them first"
        )
    if n > 1 and lanes.npts.max() <= 2 * round(max_lag * rates[0]) + 1:
        raise ValueError(
            "max_lag: must be less than half the length of the longest trace, "
            f"{lanes.npts.max() / rates[0]:g} s, not {max_lag:g} s"
        )
    starts, origins = lanes.start, _origins(lanes)
    out = _xcorr.cluster(data, rates, (starts - origins) / _NS, **params)
    shift_ns = np.round(out["shift"] * _NS).astype(np.int64)
    traces = pd.DataFrame(
        {
            "seed_id": pd.Series(ids, dtype="str"),
            "starttime": starts.astype("datetime64[ns]"),
            "patch": lanes.patch,
            "cluster": out["cluster"],
            "time_shift": out["shift"],
            "stack_cc": out["stack_cc"],
            "reference_time": (origins - shift_ns).astype("datetime64[ns]"),
        }
    )
    pair = ("trace", "other")
    lag = get_coord(_square(out["lag"], n, 0.0, sign=-1), units="s")
    pairs = Patch(
        _square(out["cc"], n, 1.0),
        {**dict.fromkeys(pair, np.arange(n)), "lag": (pair, lag)},
        pair,
        {**params, "sampling_rate": float(rates[0]) if n else math.nan},
    )
    return Clusters(traces, pairs, out["linkage"])


def _pick_table(picks, phase: str) -> pd.DataFrame:
    """The picks of ``phase`` with a time: network, station, location,
    channel, time (ns), event_id and resource_id."""
    if isinstance(picks, pd.DataFrame):
        require_columns(picks, ("network", "station", "time", "phase_hint"), "picks")
        table = conform(picks, "picks")
        hint = table["phase_hint"].to_numpy(dtype=object)
        table = table[_keep(table, hint, phase_kind(hint), (phase,))]
    else:
        table = phase_picks(to_tables(picks), (phase,), arrivals=False)
    table = timed_picks(table)
    cols = ["network", "station", "location", "channel", "event_id", "resource_id"]
    out = pd.DataFrame(
        {c: table[c].fillna("").astype(str).to_numpy(dtype=object) for c in cols}
    )
    out["time"] = table["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    out["p"] = np.arange(len(out))
    return out


def _match(lanes: _lanes.Lanes, picks: pd.DataFrame):
    """The pick of each lane (a row of ``picks``, or -1): the first listed on
    its own channel, else the first of its instrument; and the lanes with
    picks of several events."""
    order = picks.sort_values("time", kind="stable")
    groups = {
        key: (g["time"].to_numpy(), g["p"].to_numpy())
        for key, g in order.groupby(["network", "station"], sort=False)
    }
    loc = picks["location"].to_numpy(dtype=object)
    cha = picks["channel"].to_numpy(dtype=object)
    event = picks["event_id"].to_numpy(dtype=object)
    none = (np.zeros(0, np.int64), np.zeros(0, np.int64))
    chosen = np.full(len(lanes), -1, dtype=np.int64)
    ambiguous = []
    codes = zip(*lanes.codes().values(), strict=True)
    for k, (network, station, location, channel) in enumerate(codes):
        times, rows = groups.get((network, station), none)
        lo = np.searchsorted(times, lanes.start[k], side="left")
        hi = np.searchsorted(times, lanes.end[k], side="right")
        found = [
            p
            for p in np.sort(rows[lo:hi])
            if (not loc[p] or loc[p] == location)
            and (len(cha[p]) < 2 or cha[p][:2] == channel[:2])
        ]
        if len({event[p] or f"#{p}" for p in found}) > 1:
            ambiguous.append(k)
        elif found:
            exact = [p for p in found if loc[p] == location and cha[p] == channel]
            chosen[k] = (exact or found)[0]
    return chosen, ambiguous


def _check_clustering(lanes: _lanes.Lanes, clusters: Clusters) -> None:
    """``ValueError`` unless ``clusters`` are of these lanes: as many traces,
    with the same ids, start times and sampling rate, in the same order, and
    valid reference times and shifts."""
    traces = clusters.traces
    needed = ("reference_time", "time_shift", "cluster", "seed_id", "starttime")
    require_columns(traces, needed, "the clusters' traces")
    if len(lanes) != len(traces):
        raise ValueError(
            f"the waveforms have {len(lanes)} traces but the clustering "
            f"{len(traces)}: pass the waveforms that were clustered"
        )
    ids = traces["seed_id"].tolist()
    starts = traces["starttime"].to_numpy(dtype="datetime64[ns]")
    rate = clusters.pairs.attrs["sampling_rate"]
    for k, (name, start) in enumerate(
        zip(lanes.ids, lanes.start.view("datetime64[ns]"), strict=True)
    ):
        if name != ids[k] or start != starts[k]:
            raise ValueError(
                f"trace {k} is {name} starting {start}, but the clustering's "
                f"trace {k} is {ids[k]} starting {starts[k]}: pass the waveforms "
                "that were clustered"
            )
        if not _lanes.same_rate(lanes.rate[k], rate):
            raise ValueError(
                f"trace {k} ({name}) has {lanes.rate[k]} Hz but the clustering "
                f"{rate} Hz: pass the waveforms that were clustered"
            )
    if traces["reference_time"].isna().any():
        raise ValueError("the clustering has reference times that are not times")
    if not np.isfinite(traces["time_shift"]).all():
        raise ValueError("the clustering has time shifts that are not finite")


#: The coordinates `trim_to()` gives a window cut at a pick, or from a
#: clustering: a patch with others of these names has them of its own.
_AT_PICK = frozenset(WINDOW[:4])
_OF_CLUSTER = frozenset({*WINDOW[:2], "cluster"})


def _window(
    lanes: _lanes.Lanes, k: int, ref_ns: int, pre_ns: int, post_ns: int, info: dict
) -> Patch | None:
    """
    Lane ``k`` cut to the samples from the one nearest ``ref - pre`` (a tie
    to the later), as many as ``(pre + post) * rate`` rounded half up, plus
    one; None when they are not all in the lane. Exact: times in
    nanoseconds, positions as fractions. ``info`` becomes coordinates, with
    ``reference_time`` and ``offset``.
    """
    # (the rate meant: 1/3 Hz, not the float next to it)
    rate = Fraction(*_patch.simplest_fraction(float(lanes.rate[k])))
    count = math.floor(Fraction(pre_ns + post_ns, _NS) * rate + Fraction(1, 2)) + 1
    rate *= Fraction(float(lanes.speed[k]))
    x = Fraction(ref_ns - pre_ns - int(lanes.start[k]), _NS) * rate
    first = math.floor(x + Fraction(1, 2))
    if first < 0 or first + count > lanes.npts[k]:
        return None
    cut = lanes.cut(k, first, count)
    coords = {name: (cut.coords.dim_map[name], c) for name, c in cut.coords.items()}
    (dim,) = [d for d in cut.dims if d != "time"]
    # (a window of a window takes new ones; `offset` is also a name for the
    # distance from a source, and an attr goes before a coordinate in
    # `Spool.select()`)
    cut_before = any(w <= coords.keys() for w in (_AT_PICK, _OF_CLUSTER))
    # (one `reference_time` is where `cluster()` counts from: it moves)
    labels_kept = set() if cut_before else coords.keys() - {"reference_time"}
    own = {dim, *cut.attrs} | labels_kept
    if taken := sorted(own.intersection(WINDOW)):
        raise ValueError(
            f"waveforms: {lanes.ids[k]} has its own {taken[0]!r}, a name that windows "
            "keep for where they were cut; give it another name in a new patch, "
            "seis.Patch(patch.data, coords, patch.dims, attrs)"
        )
    labels = {
        "reference_time": np.array([ref_ns], dtype="datetime64[ns]"),
        "offset": get_coord(np.array([float((first - x) / rate)]), units="s"),
        **{name: [value] for name, value in info.items()},
    }
    coords |= {name: ((dim,), label) for name, label in labels.items()}
    return Patch(cut.data, coords, cut.dims, dict(cut.attrs))


def trim_to(
    waveforms,
    references,
    *,
    pre: float,
    post: float,
    phase: str = "P",
) -> Spool:
    """
    Cut each trace to a window around its pick, or around where a cluster lines up.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The traces: anything that `seis.spool()` reads.
    references : Catalog, EventTables, pandas.DataFrame or Clusters
        What to cut around: the picks of a catalog, or of a table with at least
        ``network``, ``station``, ``time`` and ``phase_hint``. Or the clusters that
        `cluster()` found in these same traces: then the windows of a cluster hold
        the same part of the waveform.
    pre : float
        Start of the window (s before the reference).
    post : float
        End of the window (s after the reference).
    phase : str, default "P"
        Which picks to cut around, ``"P"`` or ``"S"``. Clusters have no phase.

    Returns
    -------
    Spool
        The windows, a patch of one channel each, in input order. They keep the true
        times of their samples, and all of one sampling rate have the same number of
        samples: the first is the one nearest to ``reference - pre``. New coordinates
        say where each was cut: ``reference_time``, ``offset`` (s, from
        ``reference - pre`` to the first sample), and ``event_id`` and ``pick_id``,
        or ``cluster``. Traces without a pick, with picks of several events, or too
        short for the window are left out, with a warning.

    Examples
    --------
    ```python
    import numpy as np
    import pandas as pd

    import seis
    import seis.waveform as wf

    t = np.arange(1000) / 100.0
    record = seis.Patch.from_timeseries(
        np.exp(-((t - 2.0) * 10) ** 2), start="2024-01-01", step=0.01,
        channel="XX.A..HHZ")
    picks = pd.DataFrame({
        "network": ["XX"], "station": ["A"], "phase_hint": ["P"],
        "time": [pd.Timestamp("2024-01-01T00:00:02")]})
    windows = wf.trim_to(record, picks, pre=1.0, post=2.0)
    print(windows[0].shape)  # (1, 301)
    ```

    More in the [guide](../user-guide/xcorr.qmd#cut-windows).
    """
    for name, value in (("pre", pre), ("post", post)):
        real = isinstance(value, numbers.Real) and not isinstance(value, bool)
        if not (real and math.isfinite(value)):
            raise ValueError(f"{name}: must be a finite number (s), got {value!r}")
    if pre + post < 0:
        raise ValueError(f"pre + post must not be negative, not {pre + post}")
    pre_ns, post_ns = round(float(pre) * _NS), round(float(post) * _NS)
    lanes = _lanes.lanes(waveforms)
    reasons: list[str] = []
    windows: list[Patch | None] = [None] * len(lanes)
    if isinstance(references, Clusters):
        _check_clustering(lanes, references)
        traces = references.traces
        ref = traces["reference_time"].to_numpy(dtype="datetime64[ns]")
        for k, label in enumerate(traces["cluster"]):
            ref_ns = int(ref[k].astype(np.int64))
            info = {"cluster": int(label)}
            windows[k] = _window(lanes, k, ref_ns, pre_ns, post_ns, info)
        unreferenced: set[int] = set()
    else:
        if phase not in ("P", "S"):
            raise ValueError(f"phase: must be 'P' or 'S', got {phase!r}")
        table = _pick_table(references, phase)
        chosen, ambiguous = _match(lanes, table)
        lanes.check_codes(np.flatnonzero(chosen >= 0))
        times = table["time"].to_numpy()
        picks, events = (table[c].to_numpy() for c in ("resource_id", "event_id"))
        for k in np.flatnonzero(chosen >= 0).tolist():
            p = chosen[k]
            info = {"pick_id": picks[p], "event_id": events[p]}
            windows[k] = _window(lanes, k, int(times[p]), pre_ns, post_ns, info)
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
        MissingWaveformWarning,
        f"left out ({'; '.join(r for r in reasons if not r.startswith('0 '))})",
        [lanes.ids[k] for k in dropped],
        noun="trace(s)",
        count=len(dropped),
    )
    return Spool([w for w in windows if w is not None])


__all__ = [
    "Clusters",
    "cluster",
    "trim_to",
]
