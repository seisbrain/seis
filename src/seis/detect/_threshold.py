"""Thresholds from a rate of false alarms (`set_thresholds()`)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from seis.citations import cite
from seis.core import _checks, _warn
from seis.warnings import MissingWaveformWarning

from . import _law
from ._bank import Bank
from ._detectors import Detectors, instrument_names
from ._records import Records, instruments

#: The noise is cut in bins of this length (s), of which each gives its largest
#: statistic: longer than a peak has to the next that does not depend on it.
BIN = 5.0
#: So many bins (10 minutes) are read at once.
PIECE = 120
#: No more than so many pieces are read, a day: it says how often noise gives
#: what it gives once a day.
PIECES = 144
#: A law needs so many bins (17 minutes): half of them are fitted, and 100 peaks
#: say a rate to 10 %.
FEWEST = 200


@cite("harris2006", "chambers2015", "rice1945")
def set_thresholds(
    detectors: Detectors,
    waveforms=None,
    *,
    false_alarm_rate: float = 1.0,
    fill_value: float | None = None,
) -> Detectors:
    r"""
    Set the thresholds of detectors, from how often noise may exceed them.

    Parameters
    ----------
    detectors : Detectors
        The detectors, from `make_detectors()`.
    waveforms : obspy.Stream, Patch or Spool, optional
        Records of the noise at the stations of the detectors, such as those to
        scan, filtered as these are. Up to a day of them is used, in pieces of
        10 minutes from anywhere in them. The events of the detectors are left
        out; apart from these the records should be mostly noise, so for a swarm
        take some from before it. Without records the thresholds are those of
        theory.
    false_alarm_rate : float, default 1.0
        How often noise may give a detection, on average, at each station (a
        day). The detectors of a station share it equally. At most 1000.
    fill_value : float, optional
        What the missing samples of a channel are taken as, where another one of
        the detector has records, as in `scan()`. By default only the parts of
        the records are used that have all channels.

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
        minutes of noise on all of their channels.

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

    ex, before = examples.make_swarm(), examples.make_swarm(1, 0)
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, before.waveforms)
    print(detectors.table[["station", "threshold"]])
    ```
    """
    rate = _checks.positive("false_alarm_rate", false_alarm_rate)
    if rate > 1000.0:
        raise ValueError(f"false_alarm_rate: must be at most 1000, got {rate}")
    table = detectors.table
    laws: dict[int, _law.Law] = {}
    for records in instruments(waveforms) if waveforms is not None else ():
        bank = Bank(detectors, records, fill_value)
        if len(bank.rows):
            found = _fitted(detectors, bank, records)
            laws.update(zip(bank.rows.tolist(), found, strict=False))
    without = [i for i in range(len(table)) if i not in laws]
    if waveforms is not None:
        _warn.warn_events(
            MissingWaveformWarning,
            "with less than 17 minutes of noise on all of their channels have the "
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
    table = table.assign(
        false_alarm_rate=rate,
        threshold=[law.level(r) for law, r in zip(ordered, share, strict=True)],
        noise_dimension=[2.0 * (law.a + law.b) for law in ordered],
        noise_log_scale=[law.log_scale for law in ordered],
    )
    return replace(detectors, table=table)


def _fitted(detectors: Detectors, bank: Bank, records: Records) -> list[_law.Law]:
    """The law of each detector of an instrument from the noise of its records,
    none where there is too little."""
    bins = round(BIN * records.rate)
    length = PIECE * bins
    pieces = [
        (first, min(length, last - first))
        for start, last in records.stretches(bank.size)
        for first in range(start, last, length)
    ]
    if len(pieces) > PIECES:
        # (any at random, but always the same ones)
        some = np.random.default_rng(0).choice(len(pieces), PIECES, replace=False)
        pieces = [pieces[i] for i in np.sort(some).tolist()]
    peaks, start = [np.empty((len(bank.rows), 0))], [np.empty(0, dtype=np.int64)]
    for first, count in pieces:
        found, at = bank.maxima(bank.read(first, count + bank.size - 1), bins)
        peaks.append(found)
        start.append(first + at)
    largest: np.ndarray = np.concatenate(peaks, axis=1)
    at = np.concatenate(start)
    # Without the bins that hold a part of the window of a known event, and
    # those without a signal.
    events = detectors.events
    times = events["time"][events["detector"].isin(bank.rows)]
    known = records.index(times.to_numpy("datetime64[ns]").astype(np.int64))
    known = np.sort(known) - bank.before
    low, high = at - bank.size, at + bins + bank.size
    free = np.searchsorted(known, low) == np.searchsorted(known, high)
    noise: np.ndarray = largest[:, free & (largest > 0.0).all(axis=0)]
    if noise.shape[1] < FEWEST:
        return []
    per_day = _law.DAY * records.rate / bins
    return [
        _law.fitted(row, per_day, len(basis))
        for row, basis in zip(noise, bank.bases, strict=True)
    ]
