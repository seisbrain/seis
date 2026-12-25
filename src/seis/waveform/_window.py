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
from seis.core.select import check_picks, phase_picks, timed_picks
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
        A row for each trace, in input order: its ``seed_id``, ``time_min`` and
        ``patch`` (the place of its patch in ``seis.spool(waveforms)``), and

        - ``event_id``, of a window that `trim_to()` cut at a pick, else ``""``.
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
    tree : numpy.ndarray
        The dendrogram, a SciPy linkage matrix on the distance ``1 - cc`` (2 for a
        pair that was not measured).
    """

    traces: pd.DataFrame
    pairs: Patch
    tree: np.ndarray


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
    max_lag: float = 0.3,
    linkage: str = "single",
    min_cc: float = 0.5,
) -> Clusters:
    """
    Cluster waveforms by similarity, and find what lines them up.

    Every two traces are correlated, whatever their station and channel, and the most
    similar ones joined first, as in Detex. To group earthquakes, give the traces of
    one channel: ``windows.select(station="S000", location="00", channel="HHZ")``.
    Nothing is cut or moved: `trim_to()` cuts the lined-up windows.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The traces, of one sampling rate, such as the windows of `trim_to()`:
        anything that `seis.spool()` reads. They are compared as they are, so filter
        them first. The windows of `trim_to()` are compared pick to pick, other
        traces from their first samples.
    max_lag : float, default 0.3
        Longest delay (s) that is looked for between two traces, either way. So much
        at each end of a trace is not compared.
    linkage : str, default "single"
        How clusters are joined: by their most similar pair (``"single"``), the least
        similar one (``"complete"``), or the mean of the pairs (``"average"``) or of
        the clusters that were joined (``"weighted"``).
    min_cc : float, default 0.5
        Lowest correlation with which clusters are joined, from 0 to 1.

    Returns
    -------
    Clusters
        ``traces``, a table with each trace's cluster and time shift; ``pairs``, the
        correlation and lag of each pair; and ``tree``, the dendrogram.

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
    lanes = _lanes.some(waveforms)
    ids, rates, n = lanes.ids, _lanes.equal_rates(lanes.rate), len(lanes)
    other = [ids[k] for k in np.flatnonzero(rates != rates[0])]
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
    # (halves up, as the kernel rounds)
    if n > 1 and lanes.npts.max() < 2 * math.floor(max_lag * rates[0] + 0.5) + 2:
        raise ValueError(
            f"max_lag: without {max_lag:g} s at each end nothing is left of the "
            f"longest trace, {lanes.npts.max() / rates[0]:g} s"
        )
    starts, origins = lanes.start, _origins(lanes)
    out = _xcorr.cluster(data, rates, (starts - origins) / _NS, **params)
    shift_ns = np.round(out["shift"] * _NS).astype(np.int64)
    traces = pd.DataFrame(
        {
            "seed_id": pd.Series(ids, dtype="str"),
            "time_min": starts.astype("datetime64[ns]"),
            "patch": lanes.patch,
            "event_id": pd.Series(
                [x or "" for x in lanes.coordinate("event_id")], dtype="str"
            ),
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
        {**params, "sampling_rate": float(rates[0])},
    )
    return Clusters(traces, pairs, out["linkage"])


def _pick_table(picks, phase: str) -> pd.DataFrame:
    """The picks of ``phase`` with a time: network, station, location,
    channel, time (ns), event_id and resource_id."""
    if isinstance(picks, pd.DataFrame):
        check_picks(picks)
        tables = conform(picks, "picks")
    else:
        tables = to_tables(picks)
    table = timed_picks(phase_picks(tables, (phase,), arrivals=False))
    cols = ["network", "station", "location", "channel", "event_id", "resource_id"]
    out = pd.DataFrame(
        {c: table[c].fillna("").astype(str).to_numpy(dtype=object) for c in cols}
    )
    out["time"] = table["time"].to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return out


def _match(lanes: _lanes.Lanes, picks: pd.DataFrame) -> tuple[list[int], list[int]]:
    """The lane and the pick (a row of ``picks``) of each window: for every lane
    one of each event that it holds a pick of, in order of time. Of several picks
    of an event it is the first listed of its own channel, else of its instrument."""
    order = picks.sort_values("time", kind="stable")
    groups = {
        key: (g["time"].to_numpy(), g.index.to_numpy())
        for key, g in order.groupby(["network", "station"], sort=False)
    }
    none = (np.zeros(0, np.int64), np.zeros(0, np.int64))
    names = ("location", "channel", "event_id", "time")
    loc, cha, event, time = (picks[name].tolist() for name in names)
    lane: list[int] = []
    chosen: list[int] = []
    codes = zip(*lanes.codes().values(), strict=True)
    for k, (network, station, location, channel) in enumerate(codes):
        times, rows = groups.get((network, station), none)
        lo = np.searchsorted(times, lanes.start[k], side="left")
        hi = np.searchsorted(times, lanes.end[k], side="right")
        found = [
            p
            for p in np.sort(rows[lo:hi]).tolist()
            if (not loc[p] or loc[p] == location)
            and (len(cha[p]) < 2 or cha[p][:2] == channel[:2])
        ]
        found.sort(key=lambda p: (loc[p], cha[p]) != (location, channel))
        of_event: dict = {}
        for p in found:
            of_event.setdefault(event[p] or p, p)
        chosen += sorted(of_event.values(), key=time.__getitem__)
        lane += [k] * len(of_event)
    return lane, chosen


def _check_clustering(lanes: _lanes.Lanes, clusters: Clusters) -> None:
    """``ValueError`` unless ``clusters`` are of these lanes: as many traces,
    with the same ids, start times and sampling rate, in the same order, and
    valid reference times and shifts."""
    traces = clusters.traces
    needed = ("reference_time", "time_shift", "cluster", "seed_id", "time_min")
    require_columns(traces, needed, "the clusters' traces")
    if len(lanes) != len(traces):
        raise ValueError(
            f"the waveforms have {len(lanes)} traces but the clustering "
            f"{len(traces)}: pass the waveforms that were clustered"
        )
    ids = traces["seed_id"].tolist()
    starts = traces["time_min"].to_numpy(dtype="datetime64[ns]")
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
    Cut a window around each pick, or around where the traces of a cluster line up.

    A record gives a window for each event that it holds a pick of: of several picks
    of one event, that of its own channel, or else the first of its instrument.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The records, of each event or continuous: anything that `seis.spool()` reads.
    references : path, Catalog, Event, EventTables, pandas.DataFrame or Clusters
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
        The windows, a patch of one channel each, in the order of the records and
        then of time. They keep the true times of their samples, and all of one
        sampling rate have the same number of samples: the first is the one nearest
        to ``reference - pre``. New coordinates say where each was cut:
        ``reference_time``, ``offset`` (s, from ``reference - pre`` to the first
        sample), and ``event_id`` and ``pick_id``, or ``cluster``. Of records of one
        channel that overlap, the first with the whole window gives it. A record
        without a pick gives none, with a warning if that is so for all of them.
        Windows beyond the data are left out, with a warning.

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
    if phase not in ("P", "S"):
        raise ValueError(f"phase: must be 'P' or 'S', got {phase!r}")
    lanes = _lanes.given_lanes(waveforms)
    if isinstance(references, Clusters):
        if phase != "P":
            raise ValueError("phase: clusters have none")
        _check_clustering(lanes, references)
        rows, of = references.traces, list(range(len(lanes)))
        labels = pd.DataFrame({"cluster": rows["cluster"].astype(int)})
        chosen = of
        times = rows["reference_time"].to_numpy("datetime64[ns]").astype(np.int64)
    else:
        picks = _pick_table(references, phase)
        of, chosen = _match(lanes, picks)
        lanes.check_codes(sorted(set(of)))
        rows = picks.iloc[chosen]
        labels = rows[["resource_id", "event_id"]]
        labels = labels.set_axis(["pick_id", "event_id"], axis=1)
        times = rows["time"].to_numpy()
        if not of:
            _warn.warn_events(
                MissingWaveformWarning,
                f"without a {phase} pick in their time span left out",
                lanes.ids,
                noun="record(s)",
                count=len(lanes),
            )
    # (records of a channel may overlap: the first that holds a window has it)
    windows: dict = {}
    each = zip(of, chosen, times, labels.to_dict("records"), strict=True)
    for k, pick, time, info in each:
        key = (lanes.ids[k], pick)
        if windows.get(key) is None:
            windows.pop(key, None)
            windows[key] = _window(lanes, k, int(time), pre_ns, post_ns, info)
    beyond = [name for (name, _), window in windows.items() if window is None]
    _warn.warn_events(
        MissingWaveformWarning,
        "that reach beyond the data left out, of",
        beyond,
        noun="window(s)",
        count=len(beyond),
    )
    return Spool([w for w in windows.values() if w is not None])


__all__ = [
    "Clusters",
    "cluster",
    "trim_to",
]
