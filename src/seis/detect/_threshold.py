"""Thresholds from a rate of false alarms (`set_thresholds()`)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from seis.citations import cite
from seis.core import _lanes, _warn
from seis.warnings import MissingWaveformWarning

from . import _law
from ._bank import Bank
from ._detectors import Detectors, instrument_names, window_energies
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


@cite("harris2006", "chambers2015", "virtanen2020", "rice1945")
def set_thresholds(
    detectors: Detectors, noise, *, false_alarm_rate: float = 1.0
) -> Detectors:
    """
    Set the thresholds of detectors, from how often noise may exceed them.

    Parameters
    ----------
    detectors : Detectors
        The detectors of `make_detectors()`.
    noise : obspy.Stream, Patch, Spool or None
        Records of the same stations, filtered in the same way, that are mostly
        noise. Those to scan do if earthquakes are rare in them; for a swarm take
        some from before it. Up to a day of them is used, without the events that the
        detectors of the same instrument are made of. None for thresholds from theory,
        which are far off where the noise is not like it. A detector needs 17 minutes:
        if only some have them the others get the thresholds of theory, with a warning.
    false_alarm_rate : float, default 1.0
        How often noise may give a detection at a station (a day), all of its
        detectors together. At most 1000.

    Returns
    -------
    Detectors
        The same detectors, for `scan()`, with their thresholds in the ``table``.

    Examples
    --------
    ```python
    from seis import detect, examples

    ex, before = examples.make_swarm(), examples.make_swarm(1, 0)
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, before.waveforms)
    print(detectors.table[["station", "n_events", "threshold"]])
    ```

    More in the [guide](../user-guide/detect.qmd#detectors).
    """
    if not 0.0 < false_alarm_rate <= 1000.0:
        raise ValueError(
            "false_alarm_rate: must be above 0 and at most 1000, not "
            f"{false_alarm_rate}"
        )
    table = detectors.table
    laws: dict[int, _law.Law] = {}
    for records in instruments(_lanes.lanes(noise)) if noise is not None else ():
        bank = Bank(detectors, records)
        if len(bank.rows):
            found = _fitted(detectors, bank, records)
            laws.update(zip(bank.rows.tolist(), found, strict=False))
    without = [i for i in range(len(table)) if i not in laws]
    if noise is not None:
        if not laws:
            sites = zip(instrument_names(table), table["components"], strict=True)
            names = sorted({f"{name}[{of}]" for name, of in sites})[: _warn.MAX_LISTED]
            raise ValueError(
                "noise: no detector has the 17 minutes that it needs, on all of its "
                f"channels and without its events: {', '.join(names)}"
            )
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
    sharing = table.groupby(["network", "station"])["station"].transform("size")
    share = false_alarm_rate / sharing
    ordered = tuple(laws[i] for i in range(len(table)))
    table = table.assign(
        false_alarm_rate=float(false_alarm_rate),
        threshold=[law.level(r) for law, r in zip(ordered, share, strict=True)],
    )
    return replace(detectors, table=table, _laws=ordered)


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
    energies = []
    for first, count in pieces:
        data = bank.read(first, count + bank.size - 1)
        found, at = bank.maxima(data, bins)
        peaks.append(found)
        start.append(first + at)
        energies.append(window_energies(data, bank.size).sum(axis=0))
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
    samples = _law.independent_samples(np.concatenate(energies))
    return [
        _law.fitted(row, per_day, len(basis), samples)
        for row, basis in zip(noise, bank.bases, strict=True)
    ]
