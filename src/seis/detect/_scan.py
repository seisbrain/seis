"""Detection on continuous records (`scan()`)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from seis._seis import xcorr as _xcorr
from seis.citations import cite
from seis.core import _arrays, _checks, _warn
from seis.warnings import MissingWaveformWarning

from ._bank import Bank
from ._detectors import (
    Detectors,
    instrument_names,
    level,
    magnitude_variance,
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
    "statistic": np.float64,
    "threshold": np.float64,
    "false_alarm_rate": np.float64,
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
    waveforms,
    detectors: Detectors,
    *,
    min_separation: float = 2.0,
    fill_value: float | None = None,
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
        closer to each other the one counts that noise gives least often. Two at
        the same sample are always too close.
    fill_value : float, optional
        What the missing samples of a channel are taken as, such as 0.0, where
        another one of the detector has records. By default a detector does not
        run where one of its channels is missing. See Notes.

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
        Instruments whose detectors did not run for more than a minute between
        the first and the last sample of all ``waveforms``, and detectors whose
        instrument has no records.

    See Also
    --------
    associate : Detections of several stations as events.

    Notes
    -----
    `statistic_arrays()` has the statistic. A detector runs where all of its
    channels have records for the whole window; to run on fewer channels, make
    detectors from records of fewer. Or give a ``fill_value``: then the statistic
    of a window with a filled channel is that of the other channels, and noise
    passes the threshold more or less often than you asked for. Give
    `set_thresholds()` records without the same channel and the same
    ``fill_value``, and the thresholds are right again. A gap of all channels
    stays a gap.

    Detections are peaks of the statistic. The one that noise gives least often
    comes first; what its detector explains is taken out of the records, and the
    others are judged by what is left. So an event stays that overlaps with a
    larger one, if it had a peak of its own.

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

    ex, before = examples.make_swarm(), examples.make_swarm(1, 0)
    detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, before.waveforms)
    detections = detect.scan(ex.waveforms, detectors)
    print(detections[["time", "station", "statistic", "magnitude"]])
    ```
    """
    _checks.not_negative("min_separation", min_separation)
    if detectors.table["threshold"].isna().any():
        raise ValueError("detectors: have no thresholds; call set_thresholds() first")
    rows: list[tuple] = []
    idle: dict[str, float] = {}
    spans: list[tuple] = []
    seen: set[int] = set()
    for records in instruments(waveforms):
        bank = Bank(detectors, records, fill_value)
        if len(bank.rows):
            seen.update(bank.rows.tolist())
            found, seconds = _scan(detectors, bank, records, min_separation)
            rows += found
            idle[".".join(records.site)] = seconds
            spans.append((records.time(0), records.time(records.length - 1)))
    if spans:  # (a station that stops, or begins, before the others)
        first, last = np.array(spans).T
        lacks = (first - first.min()) + (last.max() - last)
        for name, more in zip(idle, lacks / np.timedelta64(1, "s"), strict=True):
            idle[name] += float(more)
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
        "without records of all channels for a part of the time, in which their "
        "detectors did not run (with a `fill_value` they do where one channel has "
        "records)",
        [f"{name} ({s / 3600:.2f} h)" for name, s in idle.items() if s > 60.0],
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
        low = first - margin
        data = bank.read(low, last + margin + size - 1 - low)
        for a, b in whole(data, size):
            idle -= max(min(low + b, last) - max(low + a, first), 0)
        for place, which, statistic, window, before in _taken_out(bank, data, near):
            if first <= low + place < last:
                number, log_rate = bank.rows[which], bank.log_rate(which, statistic)
                rows.append(
                    (
                        log_rate,
                        number,
                        *records.site[:3],
                        records.time(low + place + bank.before),
                        statistic,
                        bank.thresholds[which],
                        np.exp(log_rate) * bank.sharing,
                        *_likeness(detectors, number, statistic, window, before),
                    )
                )
    return rows, idle / rate


def _taken_out(bank: Bank, data: np.ndarray, near: float) -> Iterator[tuple]:
    """
    The detections in ``data``: the place, the detector, the statistic, the
    window of the records without the better ones, and the energy that the noise
    before it would have in a window.

    The best comes first, and each is taken out of ``data`` before the next peak
    is judged: the window on the S wave of an event is like that on the P wave of
    a smaller one.
    """
    place, which, statistic = bank.peaks(data)
    log_rate = bank.log_rate(which, statistic)
    kept = np.flatnonzero(_apart(place.astype(np.float64), log_rate, near))
    for i in kept[np.argsort(log_rate[kept], kind="stable")].tolist():
        begin, basis = int(place[i]), bank.bases[which[i]]
        here = slice(begin, begin + bank.size)
        window = level(data[:, here])
        part = np.tensordot(np.tensordot(basis, window), basis, 1)
        left = min((part**2).sum() / (window**2).sum(), 1.0)
        if left >= bank.thresholds[which[i]]:
            earlier = level(data[:, max(begin - bank.size, 0) : max(begin, 1)])
            yield begin, which[i], left, window, (earlier**2).mean() * window.size
            data[:, here] -= part


def _likeness(
    detectors: Detectors,
    number: int,
    statistic: float,
    window: np.ndarray,
    before: float,
) -> tuple[str, float, float, float]:
    """The event of a detector that a detected ``window`` is most like, its
    correlation with it, and its magnitude with the uncertainty. ``before`` is
    the energy that a window before it would have, NaN if that is not known."""
    known = detectors.waveforms[number]
    events = detectors.events[detectors.events["detector"] == number]
    energies, energy = (known**2).sum(axis=(1, 2)), float((window**2).sum())
    cc = np.tensordot(known, window) / np.sqrt(energies * energy)
    best = int(np.abs(cc).argmax())
    # The energy of the noise is as before the window, but at most what is not
    # in the subspace: there may be another earthquake before it.
    noise = np.fmin(before, (1.0 - statistic) * energy)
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
    n, ratio = detectors.table["noise_dimension"][number], noise / signal
    error = np.sqrt((ratio + ratio**2) / n) / np.log(10.0)
    return (
        events["event_id"].iloc[best],
        cc[best],
        np.nansum(weight * magnitude),
        np.hypot(np.sqrt(scatter), error),
    )
