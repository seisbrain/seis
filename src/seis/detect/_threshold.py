"""Thresholds from a rate of false alarms (`set_thresholds()`)."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import replace

import numpy as np

from seis.citations import cite
from seis.core import _checks, _warn
from seis.warnings import MissingWaveformWarning

from . import _law
from ._bank import Bank, channel_sets, letters, on_channels
from ._detectors import Detectors, instrument_names, noise_table
from ._records import Records, instruments, live_runs

#: Of the records, up to a day is read, in this many pieces spread over them.
NOISE = 86400.0
PIECES = 144
#: The noise is cut in bins of this length (s), of which each gives its largest
#: statistic: longer than a peak has to the next that does not depend on it.
BIN = 5.0
#: A law needs so many bins without events, 17 minutes, and this share of all.
FEWEST = 200
LEAST = 0.2
#: What noise gives less often than this (a day) is an event.
NEVER = 1e-2


@cite("harris2006", "chambers2015", "rice1945")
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
        spread evenly from the first to the last. They may hold earthquakes,
        which are left out. Without records the thresholds are those of theory.
    false_alarm_rate : float, default 1.0
        How often noise may give a detection, on average, at each station (a
        day). The detectors of a station share it equally. At most 1000.

    Returns
    -------
    Detectors
        The same detectors with a ``threshold`` for each in ``table``, and in
        ``noise`` the law that gives it.

    Raises
    ------
    ValueError
        For a rate out of its range, and for records of another sampling rate
        than the detectors have.

    Warns
    -----
    MissingWaveformWarning
        Detectors that have the thresholds of theory, as less than 17 minutes
        of the records, or less than a fifth of them, are without earthquakes
        on all of their components.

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

    The 5 s that have a part of the window of an event of the detectors are left
    out, and so are those with a part of one that noise gives less than once in
    a hundred days. A law of the smaller peaks says so first, the one that has
    as many below two of them (5 % and 30 % of all), as in a swarm all of the
    larger ones may be of earthquakes; then the law fitted to what is left.

    A detector also runs where a channel is missing (see `scan()`), and there
    the noise has another law: so each set of the channels has its own, fitted
    to the same records.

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
    laws: dict[tuple[int, str], _law.Law] = {}
    for records in instruments(waveforms) if waveforms is not None else ():
        bank = Bank(detectors, records)
        if len(bank.rows):
            laws.update(_fitted(detectors, bank, records))
    components = table["components"].tolist()
    without = [i for i, all_of in enumerate(components) if (i, all_of) not in laws]
    if waveforms is not None:
        _warn.warn_events(
            MissingWaveformWarning,
            "have the thresholds of theory, as there are less than 17 minutes (or "
            "a fifth) of the records without earthquakes on all components, at",
            instrument_names(table.iloc[without]),
            noun="detector(s)",
            count=len(without),
        )
    for i, all_of in enumerate(components):
        for live in channel_sets(len(all_of)):
            on, basis = letters(all_of, live), on_channels(detectors.bases[i], live)
            if len(basis) and (i, on) not in laws:
                windows, of = detectors.waveforms[i][:, live], table["sampling_rate"]
                laws[i, on] = _law.theoretical(basis, windows, of.iloc[i])
    share = rate / table.groupby(["network", "station"])["station"].transform("size")
    levels = [
        laws[i, on].level(r)
        for i, (on, r) in enumerate(zip(components, share, strict=True))
    ]
    return replace(
        detectors,
        table=table.assign(false_alarm_rate=rate, threshold=levels),
        noise=noise_table(laws),
    )


def _pieces(records: Records, size: int) -> Iterator[tuple[int, int]]:
    """The first place of the window, and how many places, in each stretch of
    the pieces of noise: a piece goes on after a gap."""
    stretches = np.array(records.stretches(size), dtype=np.int64).reshape(-1, 2)
    ends = np.cumsum(stretches[:, 1] - stretches[:, 0])
    # (what there is without the gaps, counted from its start)
    gaps = stretches[:, 1] - ends
    total, wanted = int(ends[-1]) if len(ends) else 0, round(NOISE * records.rate)
    length = -(-wanted // PIECES)
    if total <= wanted:
        starts = np.arange(0, total, length)
    else:
        starts = np.linspace(0, total - length, PIECES).astype(np.int64)
    for start in starts.tolist():
        end = min(start + length, total)
        inside = ends[np.searchsorted(ends, start, "right") :]
        cuts = [start, *inside[inside < end].tolist(), end]
        for first, last in itertools.pairwise(cuts):
            at = np.searchsorted(ends, first, "right")
            yield int(first + gaps[at]), last - first


def _fitted(
    detectors: Detectors, bank: Bank, records: Records
) -> dict[tuple[int, str], _law.Law]:
    """The law of each detector of an instrument on each set of its channels
    from the noise of its records, none where there is too little."""
    places = round(BIN * records.rate)
    sets = channel_sets(len(bank.components))
    starts = [[np.empty(0, dtype=np.int64)] for _ in sets]
    peaks = [[np.empty((len(bank.tuned(live).detectors), 0))] for live in sets]
    for first, count in _pieces(records, bank.size):
        data = bank.read(first, count)
        for a, b, there in live_runs(data, bank.size):
            for live, start, peak in zip(sets, starts, peaks, strict=True):
                tuned = bank.tuned(live)
                if len(tuned.detectors) and not (live & ~there).any():
                    found = tuned.maxima(data[live, a : b + bank.size - 1], places)
                    start.append(first + a + places * np.arange(found.shape[1]))
                    peak.append(found)
    events = detectors.events
    mine = events["detector"].isin(bank.rows)
    times = events["time"][mine].to_numpy("datetime64[ns]").astype(np.int64)
    known = records.index(times) - bank.before
    laws = {}
    for live, start, peak in zip(sets, starts, peaks, strict=True):
        tuned = bank.tuned(live)
        found = _without_events(
            np.concatenate(start),
            np.concatenate(peak, axis=1),
            known[np.isfinite(known)],
            np.diff(tuned.offsets).tolist(),
            (places, bank.size),
            _law.DAY * records.rate / places,
        )
        on = letters(bank.components, live)
        laws.update(
            {
                (i, on): law
                for i, law in zip(tuned.detectors.tolist(), found, strict=False)
            }
        )
    return laws


def _without_events(
    start: np.ndarray,
    peaks: np.ndarray,
    known: np.ndarray,
    dimensions: list[int],
    lengths: tuple[int, int],
    per_day: float,
) -> list[_law.Law]:
    """
    The law that the largest statistics of each detector (a row of ``peaks``)
    have in the bins from ``start`` on that hold no event: none of those
    ``known``, and none that noise hardly gives. ``lengths`` are those of a bin
    and of the window.
    """
    places, size = lengths

    def free(events):
        # (none of the window of an event, wherever it is in it)
        events, low, high = np.sort(events), start - size, start + places + size
        return np.searchsorted(events, low) == np.searchsorted(events, high)

    clear = free(known)
    start, peaks = start[clear], peaks[:, clear]
    fewest = max(FEWEST, LEAST * len(clear))
    if len(start) < fewest:
        return []
    # What is an earthquake is first said by the law of the smaller peaks, as
    # the largest may all be earthquakes, and then by that of the largest of the
    # others, as noise that is not Gaussian has larger ones.
    laws = [
        _law.lower(row, per_day, d) for row, d in zip(peaks, dimensions, strict=True)
    ]
    for _ in range(2):
        rates = [law.log_rate(row) for law, row in zip(laws, peaks, strict=True)]
        clear = free(start[(np.array(rates) < np.log(NEVER)).any(axis=0)])
        if clear.sum() < fewest:
            return []
        laws = [
            _law.fitted(row[clear], per_day, d)
            for row, d in zip(peaks, dimensions, strict=True)
        ]
    return laws
