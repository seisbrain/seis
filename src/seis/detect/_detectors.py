"""Detectors from the events of a catalog (`make_detectors()`)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from seis._seis import xcorr as _xcorr
from seis.citations import cite
from seis.core import _checks, _warn
from seis.core.select import (
    first_picks,
    phase_picks,
    preferred_magnitudes,
    timed_picks,
)
from seis.core.tables import EventTables, to_tables
from seis.warnings import MissingWaveformWarning

from ._law import Law
from ._records import Records, instruments, live_runs


@dataclass(frozen=True, eq=False)
class Detectors:
    """
    Subspace detectors, of the events that each instrument recorded alike: the
    result of `make_detectors()`.

    `set_thresholds()` says from which statistic on they detect, and
    `scan()` runs them.

    Parameters
    ----------
    table : pandas.DataFrame
        A row for each detector, its index the number that results call it by.

        - ``network``, ``station``, ``location``, ``instrument`` (the channel
          codes without their last letter) and ``components`` (their last
          letters, in the order of ``bases``).
        - ``sampling_rate`` (Hz).
        - ``n_events`` and ``n_dimensions``.
        - ``energy_captured``: the mean share (0 to 1) of the energy of the
          events that is in the subspace.
        - ``false_alarm_rate`` (a day) and ``threshold`` (0 to 1), with all
          components, NaN before `set_thresholds()`.
    events : pandas.DataFrame
        A row for each event of each detector, by ``detector`` and time.

        - ``detector`` and ``event_id``.
        - ``time`` (``datetime64[ns]``): the reference time of its window, the
          same moment of the waveform for all events of a detector, their picks
          on average.
        - ``energy_captured``: the share of its energy in the subspace.
        - ``amplitude``: the root of the energy of its window, in the units of
          the waveforms.
        - ``magnitude``: its preferred one, NaN without.
    bases : tuple of numpy.ndarray
        For each detector its orthonormal waveforms (dimension, component,
        sample), the one that captures most energy first.
    waveforms : tuple of numpy.ndarray
        For each detector the windows of its events (event, component,
        sample), lined up, in the order of ``events`` and the units of the
        waveforms, each component without its mean.
    pre, post : float
        How much of the waveform is before and after the reference time (s).
    catalog : seis.core.tables.EventTables
        The catalog of the events.
    noise : pandas.DataFrame
        How often noise gives a statistic (see `set_thresholds()`, which makes
        it), a row for each detector and set of its components, as it runs on
        those that there are.

        - ``detector`` and ``components``.
        - ``n_dimensions``: those of the detector on these components.
        - ``dimension`` and ``log_scale``: $N$ and the natural logarithm of $K$.
    """

    table: pd.DataFrame
    events: pd.DataFrame
    bases: tuple[np.ndarray, ...]
    waveforms: tuple[np.ndarray, ...]
    pre: float
    post: float
    catalog: EventTables
    noise: pd.DataFrame

    def __repr__(self) -> str:
        table = self.table
        stations = len(table[["network", "station"]].drop_duplicates())
        return (
            f"Detectors({len(table)} detectors of {self.events['event_id'].nunique()} "
            f"events at {stations} stations)"
        )


def instrument_names(rows: pd.DataFrame) -> list[str]:
    """The codes of the instruments of these detectors."""
    codes = rows[["network", "station", "location", "instrument"]]
    return [".".join(row) for row in codes.itertuples(index=False)]


def magnitude_variance(detectors: Detectors) -> float:
    """How far the magnitudes of the events are from what their amplitudes say,
    those of the events of one detector compared with each other: the variance,
    0 if no detector has two events with magnitudes."""
    events = detectors.events
    off = events["magnitude"] - np.log10(events["amplitude"])
    groups = off.groupby(events["detector"])
    free = np.maximum(groups.count() - 1, 0).sum()
    return float(((off - groups.transform("mean")) ** 2).sum() / max(free, 1))


def split(window: float, before: float, rate: float) -> tuple[int, int]:
    """The samples of a window, and those of them before its reference time."""
    return max(round(window * rate), 2), round(before * rate)


@cite("harris2006", "chambers2015", "virtanen2020")
def make_detectors(
    catalog,
    waveforms,
    *,
    pre: float,
    post: float,
    phase: str = "P",
    max_lag: float = 1.0,
    min_cc: float = 0.5,
    energy: float = 0.9,
    n_dimensions: int | None = None,
) -> Detectors:
    r"""
    Make subspace detectors of the events of a catalog that look alike.

    For each instrument, the events are grouped by the correlation of their
    waveforms and lined up; the few orthonormal waveforms that make up most of
    the energy of a group are its detector. An event like no other is a
    detector of one waveform, which is a matched filter.

    Parameters
    ----------
    catalog : Catalog or EventTables
        The events with their picks, and magnitudes for those of the
        detections: anything `seis.core.tables.to_tables()` accepts.
    waveforms : obspy.Stream, Patch or Spool
        Records that hold the events: event waveforms or continuous ones, a
        stream or anything `seis.spool()` reads, filtered as the records to
        scan will be.
    pre, post : float
        How much of the waveform to use before and after the pick (s). The
        window should hold the P and the S wave and most of the coda.
    phase : {"P", "S"}, default "P"
        The picks that the windows are cut around. Events without one at a
        station have no part in its detectors.
    max_lag : float, default 1.0
        How far a pick may be off (s): the largest shift between two events.
    min_cc : float, default 0.5
        Events belong together if their correlation is at least this, or if
        others between them are alike by as much (single linkage).
    energy : float, default 0.9
        How much of the energy of its events a detector must capture on
        average: it has the fewest dimensions that do. Above 0 and at most 1.
    n_dimensions : int, optional
        The number of dimensions instead, or that of the events where there are
        fewer.

    Returns
    -------
    Detectors
        The detectors, without thresholds yet.

    Raises
    ------
    ValueError
        For an instrument with records of different sampling rates, and for
        parameters out of their range.

    Warns
    -----
    MissingWaveformWarning
        Picks of events that are in no detector, as the window around them is
        not in the waveforms on all components of the instrument (those that
        most of its events have).
    PickSkippedWarning, DuplicatePickWarning
        Picks that no program uses, and all but the first of an event at a
        station.

    See Also
    --------
    set_thresholds : From which statistic on to detect.
    seis.waveform.cluster : The grouping of single traces.

    Notes
    -----
    All components of an instrument are one waveform, with one shift. Its
    peak correlation $c_{ij}$ with that of every other event groups the events
    (single linkage at $1 - c_{ij} \le 1 - c_\min$) and lines them up, by
    walking the dendrogram, as in `seis.waveform.cluster()`, to the nearest
    sample.

    The lined-up windows of a group, each component without its mean, are the
    rows of $\mathbf X$. With its singular value decomposition

    $$
    \mathbf X = \mathbf A \boldsymbol\Sigma \mathbf U^T,
    $$

    the detector is the first $d$ columns of $\mathbf U$ (Harris, 2006). The
    share of the energy of event $e$ that they capture is

    $$
    f_e(d) = \frac{\sum_{i \le d} (A_{ei} \Sigma_i)^2}{\sum_i (A_{ei} \Sigma_i)^2}
    $$

    and $d$ is the smallest number for which its mean over the events is at
    least ``energy``. The amplitudes of the events are left as they are, as in
    Detex: a large event says more of the shape of the waveforms than a small
    one in noise.

    Examples
    --------
    ```python
    from seis import detect, examples

    ex = examples.make_swarm()
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    print(detectors)
    print(detectors.table[["station", "n_events", "n_dimensions"]])
    ```
    """
    pre, post = (_checks.not_negative(n, v) for n, v in (("pre", pre), ("post", post)))
    _checks.positive("pre + post", pre + post)
    if phase not in ("P", "S"):
        raise ValueError(f"phase: must be 'P' or 'S', got {phase!r}")
    if not 0.0 < energy <= 1.0:
        raise ValueError(f"energy: must be above 0 and at most 1, got {energy}")
    if n_dimensions is not None and n_dimensions < 1:
        raise ValueError(f"n_dimensions: must be at least 1, got {n_dimensions}")
    alike = {"max_lag": max_lag, "min_cc": min_cc}
    _xcorr.check_cluster_params(**alike)
    tables = to_tables(catalog, need_origin=False)
    picks = first_picks(timed_picks(phase_picks(tables, (phase,), arrivals=False)))
    # (in order of time, so that of the catalog does not matter)
    picks = picks.sort_values(["time", "event_id"], kind="stable")
    magnitude = preferred_magnitudes(tables)
    of_station = {key: rows for key, rows in picks.groupby(["network", "station"])}
    used: set[str] = set()
    rows, events, bases, windows = [], [], [], []
    for records in instruments(waveforms):
        here = of_station.get(records.site[:2])
        if here is None:
            continue
        cut = _windows(records, here, pre, post, max_lag)
        used.update(here["resource_id"].iloc[cut.kept])
        for group, reference, lined in _groups(records, cut, alike):
            of = here.iloc[cut.kept[group]]
            basis, amplitudes, energies = _subspace(lined, energy, n_dimensions)
            captured = (amplitudes[:, : len(basis)] ** 2).sum(axis=1)
            events.append(
                pd.DataFrame(
                    {
                        "detector": len(rows),
                        "event_id": of["event_id"].to_numpy(),
                        "time": [records.time(i) for i in reference.tolist()],
                        "energy_captured": captured / energies,
                        "amplitude": np.sqrt(energies),
                        "magnitude": magnitude[of["event_id"]].to_numpy(),
                    }
                )
            )
            rows.append(
                (
                    *records.site,
                    "".join(records.components[c] for c in cut.channels),
                    records.rate,
                    len(group),
                    len(basis),
                    (captured / energies).mean(),
                )
            )
            bases.append(basis)
            windows.append(lined)
    lost = picks[~picks["resource_id"].isin(used)]
    _warn.warn_events(
        MissingWaveformWarning,
        "without waveforms around them on all components left out, at",
        lost["network"] + "." + lost["station"],
        noun="pick(s)",
        count=len(lost),
    )
    names = ["network", "station", "location", "instrument", "components"]
    names += ["sampling_rate", "n_events", "n_dimensions", "energy_captured"]
    table = pd.DataFrame(rows, columns=names).rename_axis("detector")
    table["false_alarm_rate"] = table["threshold"] = np.nan
    return Detectors(
        table=table,
        events=pd.concat(events, ignore_index=True) if events else _NO_EVENTS.copy(),
        bases=tuple(bases),
        waveforms=tuple(windows),
        pre=pre,
        post=post,
        catalog=tables,
        noise=noise_table({}),
    )


def noise_table(laws: dict[tuple[int, str], Law]) -> pd.DataFrame:
    """`Detectors.noise` of the law of each detector and set of components."""
    names = ["detector", "components", "n_dimensions", "dimension", "log_scale"]
    rows = [
        (i, on, round(2 * law.a), 2.0 * (law.a + law.b), law.log_scale)
        for (i, on), law in sorted(
            laws.items(), key=lambda x: (x[0][0], -len(x[0][1]), x[0][1])
        )
    ]
    return pd.DataFrame(rows, columns=names)


_NO_EVENTS = pd.DataFrame(
    {
        "detector": np.array([], dtype=np.int64),
        "event_id": pd.array([], dtype="str"),
        "time": np.array([], dtype="datetime64[ns]"),
        "energy_captured": np.array([], dtype=np.float64),
        "amplitude": np.array([], dtype=np.float64),
        "magnitude": np.array([], dtype=np.float64),
    }
)


@dataclass
class _Cut:
    """The windows of the events of one instrument."""

    #: The rows of the records that have them.
    channels: list[int]
    #: The rows of the picks that have one, and the place of each pick on the
    #: grid of the records.
    kept: np.ndarray
    at: np.ndarray
    #: (event, component, sample), and the place of the first sample.
    data: np.ndarray
    first: np.ndarray
    #: The samples of the window, those of them before the reference time, and
    #: those more that `data` has at either end.
    size: int
    before: int
    lag: int


def level(windows: np.ndarray) -> np.ndarray:
    """``windows`` with each channel without its mean."""
    return windows - windows.mean(axis=-1, keepdims=True)


def _windows(
    records: Records, picks: pd.DataFrame, pre: float, post: float, max_lag: float
) -> _Cut:
    """The windows around the picks, those that have all of the components
    that most have."""
    size, before = split(pre + post, pre, records.rate)
    lag = round(max_lag * records.rate)
    at = records.index(picks["time"].to_numpy("datetime64[ns]").astype(np.int64))
    kept = np.flatnonzero(np.isfinite(at))
    first = np.rint(at[kept]).astype(np.int64) - before - lag
    data = [records.read(i, size + 2 * lag, size) for i in first.tolist()]
    there = []
    for x in data:
        _, _, live = next(live_runs(x[:, lag : lag + size], size), (0, 0, None))
        there.append(frozenset() if live is None else frozenset(np.flatnonzero(live)))
    counts = Counter(x for x in there if x)
    # (of as many the larger set, then the first by its codes)
    most = max(counts, key=lambda x: (counts[x], len(x), sorted(x)[::-1]), default=())
    whole = [i for i, x in enumerate(there) if x and x.issuperset(most)]
    channels = sorted(int(c) for c in most)
    shape = len(whole), len(channels), size + 2 * lag
    return _Cut(
        channels,
        kept[whole],
        at[kept[whole]],
        np.array([data[i][channels] for i in whole]).reshape(shape),
        first[whole],
        size,
        before,
        lag,
    )


def _groups(records: Records, cut: _Cut, alike: dict) -> Iterator[tuple]:
    """The events of each group, the places of their reference times and their
    windows lined up."""
    n, lag, size, rate = len(cut.data), cut.lag, cut.size, records.rate
    if not n:
        return
    # The components one after the other, so far apart that none meets another
    # when two events are moved past each other: the correlation of these is
    # that of all components with one lag.
    apart = np.zeros((*cut.data.shape[:2], size + lag))
    apart[..., :size] = level(cut.data[..., lag : lag + size])
    joined = np.pad(apart.reshape(n, -1), ((0, 0), (lag, 0)))
    start = (cut.first + lag + cut.before - cut.at) / rate
    found = _xcorr.cluster(list(joined), np.full(n, rate), start, **alike)
    reference = np.rint(cut.at - found["shift"] * rate).astype(np.int64)
    lined = np.full((n, len(cut.channels), size), np.nan)
    for i, first in enumerate((reference - cut.before).tolist()):
        at = first - cut.first[i]
        if 0 <= at <= 2 * lag:
            lined[i] = cut.data[i][:, at : at + size]
        else:  # (a chain of events can move one by more than two of them are)
            lined[i] = records.read(first, size, size)[cut.channels]
    whole = np.isfinite(lined).all(axis=(1, 2))
    for of in range(found["cluster"].max() + 1):
        group = np.flatnonzero((found["cluster"] == of) & whole)
        if len(group):
            yield group, reference[group], level(lined[group])


def _subspace(
    windows: np.ndarray, energy: float, n_dimensions: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The basis of lined-up ``windows``, their amplitudes along it (and along
    what is left out), and their energies."""
    rows = windows.reshape(len(windows), -1)
    left, singular, right = np.linalg.svd(rows, full_matrices=False)
    amplitudes, energies = left * singular, (rows**2).sum(axis=1)
    rank = int((singular > 1e-8 * singular[0]).sum())
    if n_dimensions is None:
        captured = (np.cumsum(amplitudes**2, axis=1) / energies[:, None]).mean(axis=0)
        n_dimensions = int(np.searchsorted(captured, energy - 1e-9)) + 1
    basis = right[: min(n_dimensions, rank)]
    return basis.reshape(-1, *windows.shape[1:]), amplitudes, energies
