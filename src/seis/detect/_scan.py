"""Detection on continuous records (`scan()`)."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis._seis import xcorr as _xcorr
from seis.citations import cite
from seis.core import _arrays, _checks, _warn
from seis.warnings import MissingWaveformWarning

from ._bank import Bank, Tuned
from ._detectors import (
    Detectors,
    instrument_names,
    level,
    magnitude_variance,
)
from ._law import Law
from ._records import Records, instruments, live_runs

#: The places of the window that are looked at at once: 3.6 hours at 40 Hz.
CHUNK = 1 << 19
#: What is left of a larger event is not noise: where the records are looked at
#: again, a detection counts from so many times the threshold on.
AGAIN = 3.0

_COLUMNS = {
    "detector": np.int64,
    "network": "str",
    "station": "str",
    "location": "str",
    "time": "datetime64[ns]",
    "statistic": np.float64,
    "threshold": np.float64,
    "false_alarm_rate": np.float64,
    "n_channels": np.int64,
    "event_id": "str",
    "cc": np.float64,
    "magnitude": np.float64,
    "magnitude_uncertainty": np.float64,
}


def statistic_arrays(data, basis) -> np.ndarray:
    r"""
    The statistic of a subspace detector over a record, on arrays.

    Parameters
    ----------
    data : array_like
        The record: a row of samples for each channel (or the samples of one),
        all of them finite.
    basis : array_like
        The orthonormal waveforms of the detector (dimension, channel, sample),
        each channel of them without a mean, as those of
        `Detectors.bases`.

    Returns
    -------
    numpy.ndarray
        The statistic (0 to 1) with the window at each sample of the record, as
        many as there are places for it.

    Notes
    -----
    With $\mathbf x$ the window, all channels one after the other and each
    without its mean, and $\mathbf u_i$ the $d$ waveforms, the statistic is

    $$
    c = \frac{\sum_{i=1}^{d} (\mathbf u_i^T \mathbf x)^2}{\mathbf x^T \mathbf x},
    $$

    the share of the energy in the space of the waveforms (Harris, 2006). For
    one waveform of one channel it is the square of the correlation
    coefficient. A window without signal has 0.

    Examples
    --------
    ```python
    import numpy as np
    from seis import detect

    t = np.arange(100) / 100.0
    waveform = np.sin(2 * np.pi * 5 * t)
    record = np.concatenate([np.zeros(300), 3.0 * waveform, np.zeros(200)])
    basis = (waveform / np.linalg.norm(waveform)).reshape(1, 1, -1)
    c = detect.statistic_arrays(record, basis)
    print(c.argmax(), c.max().round(6))  # 300 1.0
    ```
    """
    data = np.atleast_2d(_arrays.unmasked(data))
    basis = np.asarray(basis, dtype=np.float64)
    ends = np.array([0, len(basis)], dtype=np.int64)
    return _xcorr.subspace_statistic(data, basis, ends)[0]


@cite("harris2006", "chambers2015")
def scan(
    waveforms, detectors: Detectors, *, min_separation: float = 2.0
) -> pd.DataFrame:
    r"""
    Scan records for earthquakes that look like those of the detectors.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The records, filtered as those that the detectors were made of: a
        stream or anything `seis.spool()` reads. Files are read a part at a
        time, so their number does not matter.
    detectors : Detectors
        The detectors, with thresholds (`set_thresholds()`).
    min_separation : float, default 2.0
        Two detections at a station are at least so far apart (s): of those
        closer to each other the one counts that noise gives least often.

    Returns
    -------
    pandas.DataFrame
        A row for each detection at a station, in order of time.

        - ``detector``: the row of ``detectors.table``.
        - ``network``, ``station``, ``location``.
        - ``time`` (``datetime64[ns]``): of the phase that the windows were cut
          around, to the nearest sample.
        - ``statistic`` and ``threshold`` (0 to 1).
        - ``false_alarm_rate``: how often noise gives a detection as good at
          the station (a day); 0 below the smallest number.
        - ``n_channels``: how many channels it is from.
        - ``event_id``: the event of the detector that it is most like, and
          ``cc``, its correlation with that. A negative one is of the opposite
          polarity.
        - ``magnitude`` and ``magnitude_uncertainty`` (one standard deviation),
          NaN if no event of the detector has a magnitude. See Notes.

    Raises
    ------
    ValueError
        For detectors without thresholds, and for records of another sampling
        rate than theirs.

    Warns
    -----
    MissingWaveformWarning
        Channels that are missing or still for more than a minute of the
        records of their instrument, where the detectors ran on the others, if
        there are some; gaps of all channels; and detectors whose instrument
        has no records.

    See Also
    --------
    associate : Detections of several stations as events.

    Notes
    -----
    `statistic_arrays()` has the statistic. No window lies across a gap. Where
    a channel is missing or stands still for a part of a window, the detectors
    are those of the other channels: their waveforms on these, made orthonormal
    again, with the threshold for as many false alarms. A channel stands still
    where 200 samples in a row are equal, or as many as a window has if that is
    fewer; noise with a standard deviation of 0.3 counts has that less than once
    a year at 100 Hz. After a filter, that is so some seconds later, when what it
    leaves is less than 1e-12 of the largest sample.

    The detection that noise gives least often comes first. What its detector
    explains is taken out of the records, and the others are judged by what is
    left; so an event stays that overlaps with a larger one. Then the records
    around them are looked at again, until there is nothing more. What is left
    of a larger event is not noise, so there a detection counts only from three
    times the threshold on.

    The magnitude is that of the events of the detector, each corrected by the
    ratio of the amplitudes and weighted by the squared correlation with it, as
    in Detex:

    $$
    M = \frac{\sum_e r_e^2 M_e}{\sum_e r_e^2}, \qquad
    M_e = m_e + \frac{1}{2} \log_{10}
      \frac{\mathbf x^T \mathbf x - E_n}{\mathbf w_e^T \mathbf w_e}.
    $$

    $E_n$, the energy of the noise in the window $\mathbf x$, is that of the
    window before it, but at most what is outside the subspace. Detex has two
    ways to size events: by the energy in the subspace, which makes them too
    small where they are little like the known ones, and by all energy, which
    makes small ones too large. This is between the two.

    One unit of magnitude is a factor of ten in amplitude, as for local
    magnitudes of small events. The uncertainty is that of the energy of the
    noise, and how far the magnitudes of the events of one detector are from
    what their amplitudes say, both for the mean of the $M_e$ and for the new
    event (nothing, if no detector has two events with magnitudes). It knows
    nothing of an error that all of these have in common.

    Examples
    --------
    ```python
    from seis import detect, examples

    ex = examples.make_swarm()
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, ex.waveforms)
    detections = detect.scan(ex.waveforms, detectors)
    print(detections[["time", "station", "statistic", "magnitude"]])
    ```
    """
    _checks.not_negative("min_separation", min_separation)
    if detectors.table["threshold"].isna().any():
        raise ValueError("detectors: have no thresholds; call set_thresholds() first")
    rows: list[tuple] = []
    missing: Counter[str] = Counter()
    seen: set[int] = set()
    for records in instruments(waveforms):
        bank = Bank(detectors, records)
        if len(bank.rows):
            seen.update(bank.rows.tolist())
            rows += _scan(detectors, bank, records, min_separation, missing)
    table = detectors.table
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
        "without records for a part of the time",
        [f"{name} ({s / 3600:.2f} h)" for name, s in missing.items() if s > 60.0],
        noun="instrument(s) or channel(s)",
    )
    found = pd.DataFrame(rows, columns=["log_rate", *_COLUMNS])
    kept = _best(found, min_separation)
    found = found[kept].sort_values(["time", "network", "station"], kind="stable")
    return found[list(_COLUMNS)].astype(_COLUMNS).reset_index(drop=True)


def _apart(place: np.ndarray, log_rate: np.ndarray, separation: float) -> np.ndarray:
    """Which peaks have none closer than ``separation`` that noise gives less
    often (of as many the earlier one, then the one listed first)."""
    if not len(place):
        return np.zeros(0, dtype=bool)
    order, own = np.argsort(place, kind="stable"), np.arange(len(place))
    # (ranks, so that no two are as good)
    rank = np.empty(len(place), dtype=np.int64)
    rank[np.lexsort((own, log_rate[order]))] = own
    at = place[order]
    # (one's own place is always in its range)
    low = np.minimum(np.searchsorted(at, at - separation, "right"), own)
    high = np.maximum(np.searchsorted(at, at + separation, "left"), own + 1)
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


class Peak(NamedTuple):
    """A peak of the statistic of a detector."""

    #: The logarithm of how often noise gives it, the place of the window, the
    #: detector (its place among the `Tuned`) and the channels it is from.
    log_rate: float
    place: int
    which: int
    statistic: float
    live: np.ndarray


class Found(NamedTuple):
    """A detection: its peak, the window of the records without the better
    ones, and the energy that the noise before it would have in a window, NaN
    if that is not known."""

    peak: Peak
    window: np.ndarray
    before: float


def _peaks(bank: Bank, data: np.ndarray, first: int) -> Iterator[Peak]:
    """The peaks in ``data``, whose first place is ``first``."""
    for start, end, live in live_runs(data, bank.size):
        tuned = bank.tuned(live)
        if not len(tuned.detectors):
            continue
        found = tuned.peaks(data[live, start : end + bank.size - 1])
        which, statistic = found["detector"], found["statistic"]
        rates = Law(*np.array(tuned.laws)[which].T).log_rate(statistic)
        places = first + start + found["index"]
        columns = (x.tolist() for x in (rates, places, which, statistic))
        yield from (Peak(*row, live) for row in zip(*columns, strict=True))


def _scan(
    detectors: Detectors, bank: Bank, records: Records, separation: float, missing
) -> list[tuple]:
    """The detections of one instrument; the seconds without a channel are
    added to ``missing``."""
    rate, size = records.rate, bank.size
    near = separation * rate
    # (what is taken out at one place depends on what was taken out up to a
    # window before it, and so on: this is enough for all but long rows of
    # overlapping events)
    margin = int(np.ceil(near)) + 4 * size
    stretches = records.stretches(size)
    for (_, before), (after, _) in itertools.pairwise(stretches):
        missing[records.name] += (after - before - size + 1) / rate
    rows = []
    chunks = ((a, b, first) for a, b in stretches for first in range(a, b, CHUNK))
    for a, b, first in chunks:
        last = min(first + CHUNK, b)
        low, high = max(a, first - margin), min(b, last + margin)
        data = bank.read(low, high - low)
        gone = np.ones((len(data), high - low), dtype=bool)
        for start, end, live in live_runs(data, size):
            gone[live, start:end] = False
        for name, places in zip(bank.components, gone, strict=True):
            count = np.count_nonzero(places[first - low : last - low])
            missing[".".join(records.site) + name] += count / rate
        for peak, window, before in _taken_out(bank, data, near):
            place = low + peak.place
            if first <= place < last:
                tuned = bank.tuned(peak.live)
                rows.append(
                    (
                        peak.log_rate,
                        tuned.detectors[peak.which],
                        *records.site[:3],
                        records.time(place + bank.before),
                        peak.statistic,
                        tuned.thresholds[peak.which],
                        np.exp(peak.log_rate) * bank.sharing,
                        np.count_nonzero(peak.live),
                        *_likeness(detectors, tuned, peak, window, before),
                    )
                )
    return rows


def _taken_out(bank: Bank, data: np.ndarray, near: float) -> list[Found]:
    """
    The detections in ``data``, places counted from its start. The best comes
    first, and each is taken out of ``data`` before the next is looked at: the
    window on the S wave of an event is like that on the P wave of a smaller
    one. What is left around them is looked at again, until there is nothing
    more.
    """
    size, places = bank.size, data.shape[1] - bank.size + 1
    times = 1.0
    found: list[Found] = []
    taken = np.zeros(data.shape[1], dtype=bool)
    look = [(0, places)]
    while look:
        done = np.array([one.peak.place for one in found])
        peaks = [
            peak
            for first, last in look
            for peak in _peaks(bank, data[:, first : last + size - 1], first)
            if not (np.abs(done - peak.place) < near).any()
        ]
        rates = np.array([peak.log_rate for peak in peaks])
        at = np.array([peak.place for peak in peaks], dtype=np.float64)
        kept = np.flatnonzero(_apart(at, rates, near))
        look = []
        for peak in (peaks[i] for i in kept[np.argsort(rates[kept], kind="stable")]):
            tuned = bank.tuned(peak.live)
            basis = tuned.basis[slice(*tuned.offsets[peak.which :][:2])]
            begin = peak.place
            here = slice(begin, begin + size)
            window = level(data[peak.live, here])
            part = np.tensordot(np.tensordot(basis, window), basis, 1)
            if taken[here].any():
                statistic = (part**2).sum() / (window**2).sum()
                if statistic < times * tuned.thresholds[peak.which]:
                    continue
                log_rate = tuned.laws[peak.which].log_rate(statistic)
                peak = peak._replace(statistic=statistic, log_rate=log_rate)
            before = np.nan
            if begin > 0:
                earlier = level(data[peak.live, max(begin - size, 0) : begin])
                before = (earlier**2).mean() * window.size
            data[peak.live, here] -= part
            taken[here] = True
            found.append(Found(peak, window, before))
            # (each window that has some of this one, once)
            first, last = max(begin - size + 1, 0), min(begin + size, places)
            look.append((first, last))
        look, times = _joined(look), AGAIN
    return found


def _joined(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The ranges in order, those that meet as one."""
    out: list[tuple[int, int]] = []
    for first, last in sorted(ranges):
        if out and first <= out[-1][1]:
            first, last = out[-1][0], max(out.pop()[1], last)
        out.append((first, last))
    return out


def _likeness(
    detectors: Detectors, tuned: Tuned, peak: Peak, window: np.ndarray, before: float
) -> tuple[str, float, float, float]:
    """The event of a detector that a detected ``window`` is most like, its
    correlation with it, and its magnitude with the uncertainty. ``before`` is
    the energy that a window before it would have, NaN if that is not known."""
    number = tuned.detectors[peak.which]
    known = detectors.waveforms[number][:, peak.live]
    events = detectors.events[detectors.events["detector"] == number]
    energies, energy = (known**2).sum(axis=(1, 2)), float((window**2).sum())
    cc = np.tensordot(known, window) / np.sqrt(energies * energy)
    best = int(np.abs(cc).argmax())
    # The energy of the noise is as before the window, but at most what is not
    # in the subspace: there may be another earthquake before it.
    noise = np.fmin(before, (1.0 - peak.statistic) * energy)
    signal = energy - noise
    magnitude = events["magnitude"].to_numpy() + 0.5 * np.log10(signal / energies)
    weight = np.where(np.isfinite(magnitude), cc**2, 0.0)
    if not weight.any():
        return events["event_id"].iloc[best], cc[best], np.nan, np.nan
    weight = weight / weight.sum()
    scatter = magnitude_variance(detectors) * (1.0 + (weight**2).sum())
    # Energies of noise of n dimensions have a variance of 2 / n of their square,
    # and here two of them differ; and twice the product of signal and noise one
    # of 4 / n of the energies of both.
    law, ratio = tuned.laws[peak.which], noise / signal
    error = np.sqrt((ratio + ratio**2) / (2.0 * (law.a + law.b))) / np.log(10.0)
    return (
        events["event_id"].iloc[best],
        cc[best],
        np.nansum(weight * magnitude),
        np.hypot(np.sqrt(scatter), error),
    )
