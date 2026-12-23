"""Thresholds from a rate of false alarms (`set_thresholds()`)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from seis.citations import cite
from seis.core import _checks, _warn
from seis.warnings import MissingWaveformWarning

from . import _law
from ._bank import Bank
from ._detectors import Detectors, instrument_names
from ._records import Records, instruments, live_runs

#: Of the records, up to a day is read, in this many pieces spread over them.
NOISE = 86400.0
PIECES = 144
#: The noise is cut in bins of this length (s), of which each gives its largest
#: statistic: longer than a peak has to the next that does not depend on it.
BIN = 5.0
#: A law needs so many bins, 17 minutes.
FEWEST = 200
#: What noise gives less often than this (a day) is an event.
NEVER = 1e-3


@cite("harris2006", "chambers2015", "rice1945", "wiechecki2001")
def set_thresholds(
    detectors: Detectors, waveforms=None, *, false_alarm_rate: float = 1.0
) -> Detectors:
    r"""
    Set the thresholds of detectors, from how often noise may exceed them.

    Parameters
    ----------
    detectors : Detectors
        The detectors, from `make_detectors()`.
    waveforms : obspy.Stream, Patch or Spool, optional
        Records of the noise at the stations of the detectors, such as those to
        scan, filtered as these are. Up to a day of them is used, in pieces
        spread evenly from the first to the last. They may hold earthquakes:
        those that noise would not give in a thousand days are left out, as are
        the events of the detectors. Without records the thresholds are those
        of theory.
    false_alarm_rate : float, default 1.0
        How often noise may give a detection, on average, at each station (a
        day). The detectors of a station share it equally. At most 1000.

    Returns
    -------
    Detectors
        The same detectors with a ``threshold`` for each in ``table``, and the
        law of the noise that gives it.

    Raises
    ------
    ValueError
        For a rate out of its range, and for records of another sampling rate
        than the detectors have.

    Warns
    -----
    MissingWaveformWarning
        Detectors that have the thresholds of theory, as there are less than 17
        minutes of noise on all of their components.

    See Also
    --------
    scan : Run the detectors.

    Notes
    -----
    In Gaussian noise the statistic of a detector of $d$ dimensions has a beta
    distribution with the parameters $a = d / 2$ and $b = (N - d) / 2$, where
    $N$ is the number of independent samples in a window (Harris, 2006). A
    continuous record is another matter: neighbouring samples give nearly the
    same statistic, so its probability at one sample says little of how many
    false alarms there are in a day. A process that changes smoothly exceeds a
    level as often as it has values near it and changes fast enough to cross it
    (Rice, 1945), so the peaks from $c$ on number

    $$
    \nu(c) = K \, c^{a - 1/2} (1 - c)^{b - 1/2}
    $$

    a day. The threshold is where $\nu$ is the rate of one detector.

    **With records**, $K$ and $b$ are fitted to them, as Detex fits its beta
    distribution, by maximum likelihood. Of each 5 s the largest statistic
    counts, and of these the 300 largest (or the upper half, if that is less),
    as noise that is not Gaussian differs from the law, and its tail is what
    matters. The largest tenth of them says only how many they are, as they may
    be small earthquakes.

    **Without**, $N$ and $K$ are those of Gaussian noise that has the spectrum
    of the events on each channel.

    [About subspace detection](../about/detect.qmd#false-alarms) says how many
    false alarms there are on noise of several kinds.

    Examples
    --------
    ```python
    from seis import detect, examples

    ex = examples.make_swarm()
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, ex.waveforms, false_alarm_rate=1.0)
    print(detectors.table[["station", "threshold"]])
    ```
    """
    rate = _checks.positive("false_alarm_rate", false_alarm_rate)
    if rate > 1000.0:
        raise ValueError(f"false_alarm_rate: must be at most 1000, got {rate}")
    table = detectors.table
    laws: dict[int, _law.Law] = {}
    for records in instruments(waveforms) if waveforms is not None else ():
        bank = Bank(detectors, records)
        if not len(bank.rows):
            continue
        found = _fitted(detectors, bank, records)
        laws.update(zip(bank.rows.tolist(), found, strict=False))
    without = [i for i in range(len(table)) if i not in laws]
    if waveforms is not None:
        _warn.warn_events(
            MissingWaveformWarning,
            "with less than 17 minutes of noise on all components have the "
            "thresholds of theory, at",
            instrument_names(table.iloc[without]),
            noun="detector(s)",
            count=len(without),
        )
    for i in without:
        rate_of = table["sampling_rate"].iloc[i]
        laws[i] = _law.theoretical(detectors.bases[i], detectors.waveforms[i], rate_of)
    share = rate / table.groupby(["network", "station"])["station"].transform("size")
    ordered = [laws[i] for i in range(len(table))]
    return detectors._replace(
        false_alarm_rate=rate,
        threshold=[law.level(r) for law, r in zip(ordered, share, strict=True)],
        noise_dimension=[2.0 * (law.a + law.b) for law in ordered],
        noise_log_scale=[law.log_scale for law in ordered],
    )


def _pieces(records: Records, size: int) -> Iterator[tuple[int, int]]:
    """The first place of the window, and how many places, in each piece of
    noise."""
    stretches = np.array(records.stretches(size), dtype=np.int64).reshape(-1, 2)
    lengths = stretches[:, 1] - stretches[:, 0]
    total, wanted = int(lengths.sum()), round(NOISE * records.rate)
    length = -(-wanted // PIECES)
    if total <= wanted:
        starts = np.arange(0, total, length)
    else:
        starts = np.linspace(0, total - length, PIECES).astype(np.int64)
    ends = np.cumsum(lengths)
    for start in starts.tolist():
        i = np.searchsorted(ends, start, "right")
        left = int(ends[i] - start)
        yield int(stretches[i, 1]) - left, min(length, left)


def _fitted(detectors: Detectors, bank: Bank, records: Records) -> list[_law.Law]:
    """The law of each detector of an instrument from the noise of its records,
    none where there is too little."""
    places = round(BIN * records.rate)
    start, peaks = _noise(bank, records, places)
    events = detectors.events
    mine = events["detector"].isin(bank.rows)
    times = events["time"][mine].to_numpy("datetime64[ns]").astype(np.int64)
    known = records.index(times) - bank.before
    known = known[np.isfinite(known)]
    laws: list[_law.Law] = []
    while True:
        # (none of the window of an event, wherever it is in it)
        known = np.sort(known)
        low, high = start - bank.size, start + places + bank.size
        free = np.searchsorted(known, low) == np.searchsorted(known, high)
        if free.sum() < FEWEST:
            return []
        start, peaks = start[free], peaks[:, free]
        laws = [
            _law.fitted(row, _law.DAY * records.rate / places, len(detectors.bases[i]))
            for i, row in zip(bank.rows.tolist(), peaks, strict=True)
        ]
        rates = [law.log_rate(row) for law, row in zip(laws, peaks, strict=True)]
        event = (np.array(rates) < np.log(NEVER)).any(axis=0)
        if not event.any():
            return laws
        known = start[event].astype(np.float64)


def _noise(bank: Bank, records: Records, places: int) -> tuple[np.ndarray, np.ndarray]:
    """The first place of each bin of the records with all channels, and the
    largest statistic of each detector (a row) in it."""
    whole = bank.tuned(np.ones(len(bank.components), dtype=bool))
    starts = [np.empty(0, dtype=np.int64)]
    peaks = [np.empty((len(bank.rows), 0))]
    for first, count in _pieces(records, bank.size):
        data = bank.read(first, count)
        for a, b, live in live_runs(data, bank.size):
            if live.all():
                found = whole.maxima(data[:, a : b + bank.size - 1], places)
                starts.append(first + a + places * np.arange(found.shape[1]))
                peaks.append(found)
    return np.concatenate(starts), np.concatenate(peaks, axis=1)
