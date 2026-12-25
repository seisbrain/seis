"""Detection on continuous records (`scan()`)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from seis.citations import cite
from seis.core import _checks, _lanes, _warn
from seis.warnings import MissingWaveformWarning

from ._bank import Bank
from ._detectors import (
    WINDOWS_BEFORE,
    Detectors,
    instrument_names,
    level,
    magnitude_variance,
    window_energies,
)
from ._records import Records, instruments, whole

#: The places of the window that are looked at at once, 3.6 hours at 40 Hz: the
#: memory that a scan takes does not depend on the length of the records.
CHUNK = 1 << 19

_COLUMNS = {
    "detector": np.int64,
    "network": "str",
    "station": "str",
    "location": "str",
    "time": "datetime64[ns]",
    "sampling_rate": np.float64,
    "statistic": np.float64,
    "threshold": np.float64,
    "false_alarm_rate": np.float64,
    "event_id": "str",
    "event_time": "datetime64[ns]",
    "cc": np.float64,
    "magnitude": np.float64,
    "magnitude_type": "str",
    "magnitude_uncertainty": np.float64,
    "magnitude_uncertainty_shared": np.float64,
}


@cite("harris2006", "chambers2015")
def scan(
    waveforms,
    detectors: Detectors,
    *,
    min_separation: float = 2.0,
    fill_value: float | None = None,
) -> pd.DataFrame:
    """
    Scan records for earthquakes that look like those of the detectors.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The records, filtered as those that the detectors were made of: anything that
        `seis.spool()` reads. Files are read a part at a time.
    detectors : Detectors
        The detectors of `make_detectors()`, with the thresholds of
        `set_thresholds()`.
    min_separation : float, default 2.0
        Shortest time (s) between two detections at a station. Of closer ones the one
        counts that noise gives least often.
    fill_value : float, optional
        What a missing channel is taken as while another one has records, such as
        0.0. Without it, detectors run only where all of their channels have records.

    Returns
    -------
    pandas.DataFrame
        A row for each detection at a station, in order of time.

        - ``detector``: the row of ``detectors.table``.
        - ``network``, ``station``, ``location``.
        - ``time`` (``datetime64[ns]``): of the phase that the windows were cut
          around, to the nearest sample, and the ``sampling_rate`` (Hz).
        - ``statistic``: the share (0 to 1) of the energy of the window that the
          detector explains, and its ``threshold``.
        - ``false_alarm_rate``: how often noise gives a detection as good at the
          station (a day).
        - ``event_id``: the event of the detector that it is most like, and
          ``event_time``, when the same phase of that one was.
        - ``cc``: its correlation with that event, negative for the opposite polarity.
        - ``magnitude`` and ``magnitude_uncertainty`` (one standard deviation),
          NaN if no event of the detector has a magnitude and is above the noise.
        - ``magnitude_type``: that of the magnitudes of these events, empty if they
          have several.
        - ``magnitude_uncertainty_shared``: the part of it that all stations have in
          common, as their magnitudes come from those of the same events.

    Examples
    --------
    ```python
    from seis import detect, examples

    ex, before = examples.make_swarm(), examples.make_swarm(1, 0)
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, before.waveforms)
    detections = detect.scan(ex.waveforms, detectors)
    print(detections[["time", "station", "statistic", "magnitude"]])
    ```

    More in the [guide](../user-guide/detect.qmd#scan).
    """
    _checks.not_negative("min_separation", min_separation)
    if "threshold" not in detectors.table:
        raise ValueError(
            "detectors: have no thresholds: set them with "
            "seis.detect.set_thresholds(detectors, noise)"
        )
    rows: list[tuple] = []
    idle: dict[str, float] = {}
    never: set[str] = set()
    spans: list[tuple] = []
    seen: set[int] = set()
    lanes = _lanes.given_lanes(waveforms)
    if not len(lanes):
        return pd.DataFrame(columns=list(_COLUMNS)).astype(_COLUMNS)
    for records in instruments(lanes):
        bank = Bank(detectors, records, fill_value)
        if len(bank.rows):
            seen.update(bank.rows.tolist())
            found, seconds = _scan(detectors, bank, records, min_separation)
            rows += found
            name = ".".join(records.site)
            idle[name] = seconds
            if round(seconds * records.rate) > records.length - bank.size:
                never.add(name)
            spans.append((records.time(0), records.time(records.length - 1)))
    table = detectors.table
    if not spans:
        names = ", ".join(sorted(set(instrument_names(table)))[: _warn.MAX_LISTED])
        raise ValueError(
            f"waveforms: none are of an instrument of the detectors: {names}"
        )
    # (a station that stops, or begins, before the others)
    first, last = np.array(spans).T
    lacks = (first - first.min()) + (last.max() - last)
    for name, more in zip(idle, lacks / np.timedelta64(1, "s"), strict=True):
        idle[name] += float(more)
    without = table.loc[~np.isin(np.arange(len(table)), sorted(seen))]
    _warn.warn_events(
        MissingWaveformWarning,
        "without records of their instrument did not run, of",
        instrument_names(without),
        noun="detector(s)",
        count=len(without),
    )
    _warn.warn_events(
        MissingWaveformWarning,
        "without a whole window of all channels for some of the time, in which their "
        "detectors did not run (with a `fill_value` they do where one channel has "
        "records)",
        [
            f"{name} ({'throughout' if name in never else f'{s / 3600:.2f} h'})"
            for name, s in idle.items()
            if s > 60.0 or name in never
        ],
        noun="instrument(s)",
    )
    found = pd.DataFrame(rows, columns=["log_rate", *_COLUMNS])
    kept = _best(found, min_separation)
    found = found[kept].sort_values(["time", "network", "station"], kind="stable")
    return found[list(_COLUMNS)].astype(_COLUMNS).reset_index(drop=True)


def _apart(place: np.ndarray, log_rate: np.ndarray, separation: float) -> np.ndarray:
    """Which peaks have none closer than ``separation``, or at the same place,
    that noise gives less often (of as many the earlier one, then the one listed
    first)."""
    if not len(place):
        return np.zeros(0, dtype=bool)
    order, own = np.argsort(place, kind="stable"), np.arange(len(place))
    # (ranks, so that no two are as good)
    rank = np.empty(len(place), dtype=np.int64)
    rank[np.lexsort((own, log_rate[order]))] = own
    at = place[order]
    # (those at the same place are always too close)
    low, high = (np.searchsorted(at, at, side) for side in ("left", "right"))
    low = np.minimum(np.searchsorted(at, at - separation, "right"), low)
    high = np.maximum(np.searchsorted(at, at + separation, "left"), high)
    ranges = np.column_stack([low, high]).ravel()
    least = np.minimum.reduceat(np.append(rank, len(rank)), ranges)[::2]
    kept = np.empty(len(place), dtype=bool)
    kept[order] = least == rank
    return kept


def _best(found: pd.DataFrame, separation: float) -> np.ndarray:
    """The best of the detections of a station that are closer than this, of
    whichever instrument."""
    kept = np.zeros(len(found), dtype=bool)
    time = found["time"].to_numpy("datetime64[ns]").astype(np.int64) / 1e9
    for rows in found.groupby(["network", "station"]).indices.values():
        at = time[rows] - time[rows].min()
        kept[rows] = _apart(at, found["log_rate"].to_numpy()[rows], separation)
    return kept


def _scan(
    detectors: Detectors, bank: Bank, records: Records, separation: float
) -> tuple[list[tuple], float]:
    """The detections of one instrument, and for how long (s) its detectors did
    not run between the first and the last sample."""
    rate, size = records.rate, bank.size
    near = separation * rate
    # What is taken out at one place depends on what was taken out up to a
    # window before it, and so on. In made-up swarms of up to 500 events an hour
    # nothing depended on more than three windows.
    margin = int(np.ceil(near)) + 4 * size
    rows, idle = [], records.length - size + 1
    parts = (
        (first, min(first + CHUNK, end))
        for start, end in records.stretches(size)
        for first in range(start, end, CHUNK)
    )
    for first, last in parts:
        low = first - margin - WINDOWS_BEFORE * size
        data = bank.read(low, last + margin + size - 1 - low)
        for a, b in whole(data, size):
            idle -= max(min(low + b, last) - max(low + a, first), 0)
        for place, which, statistic, window, noise in _taken_out(bank, data, near):
            if first <= low + place < last:
                number, log_rate = bank.rows[which], bank.log_rate(which, statistic)
                rows.append(
                    (
                        log_rate,
                        number,
                        *records.site[:3],
                        records.time(low + place + bank.before),
                        rate,
                        statistic,
                        bank.thresholds[which],
                        np.exp(log_rate) * bank.sharing,
                        *_likeness(detectors, number, statistic, window, noise),
                    )
                )
    return rows, idle / rate


def _taken_out(bank: Bank, data: np.ndarray, near: float) -> Iterator[tuple]:
    """
    The detections in ``data``: the place, the detector, the statistic, the
    window of the records without the better ones, and the energy of the noise in
    a window, as those before it say (NaN if there are none).

    The best comes first, and each is taken out of ``data`` before the next peak
    is judged: the window on the S wave of an event is like that on the P wave of
    a smaller one. Of as good ones the last comes first, as its window holds less of
    those before it than theirs of it. The noise is measured once all are taken out:
    the order must not change a magnitude.
    """
    place, which, statistic = bank.peaks(data)
    log_rate = bank.log_rate(which, statistic)
    kept = np.flatnonzero(_apart(place.astype(np.float64), log_rate, near))
    found = []
    for i in kept[np.lexsort((-place[kept], log_rate[kept]))].tolist():
        begin, basis = int(place[i]), bank.bases[which[i]]
        here = slice(begin, begin + bank.size)
        window = level(data[:, here])
        part = np.tensordot(np.tensordot(basis, window), basis, 1)
        left = min((part**2).sum() / (window**2).sum(), 1.0)
        if left >= bank.thresholds[which[i]]:
            found.append((begin, which[i], left, window))
            data[:, here] -= part
    for begin, *detection in found:
        earlier = data[:, max(begin - WINDOWS_BEFORE * bank.size, 0) : begin]
        noise = pd.Series(window_energies(earlier, bank.size).sum(axis=0)).median()
        yield begin, *detection, noise


def _likeness(
    detectors: Detectors,
    number: int,
    statistic: float,
    window: np.ndarray,
    noise: float,
) -> tuple:
    """The event of a detector that a detected ``window`` is most like, with the
    time of its window, the correlation with it, and its magnitude with the
    uncertainty and what all stations share of that. ``noise`` is the energy of the
    noise in a window, NaN if that is not known."""
    known = detectors.waveforms[number]
    events = detectors.events[detectors.events["detector"] == number]
    energies, energy = (known**2).sum(axis=(1, 2)), float((window**2).sum())
    cc = np.tensordot(known, window) / np.sqrt(energies * energy)
    best = int(np.abs(cc).argmax())
    # The signal is what the noise leaves, but at least the energy in the subspace
    # times the share of signal in the known event: that event has its own magnitude.
    share = events["amplitude"].to_numpy() ** 2 / energies
    signal = np.maximum(np.fmax(energy - noise, 0.0), statistic * energy * share)
    larger = 0.5 * np.log10(signal / (energies * share))
    magnitude = events["magnitude"].to_numpy() + larger
    sized = np.isfinite(magnitude)
    weight = np.where(sized, cc**2, 0.0)
    like = (*events[["event_id", "time"]].iloc[best], cc[best])
    if not weight.any():
        return *like, np.nan, "", np.nan, np.nan
    weight = weight / weight.sum()
    variance = magnitude_variance(detectors)
    scatter = variance * (1.0 + (weight**2).sum())
    # The energy of noise of n independent samples has a variance of 2 / n of its
    # square, and twice the product of signal and noise one of 4 / n of the energies
    # of both. The uncertainty is what one standard deviation more of signal adds.
    law, ratio = detectors._laws[number], np.maximum(energy / signal, 1.0) - 1.0
    more = np.sqrt(4.0 * ratio / law.dimension + 2.0 * ratio**2 / law.samples)
    error = np.nansum(weight * 0.5 * np.log10(1.0 + more))
    types = events["magnitude_type"][sized].unique()
    return (
        *like,
        np.nansum(weight * magnitude),
        types[0] if len(types) == 1 else "",
        np.hypot(np.sqrt(scatter), error),
        np.sqrt(variance / sized.sum()),
    )
