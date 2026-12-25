"""The detectors of one instrument, as the kernel takes them."""

from __future__ import annotations

import numpy as np

from seis._seis import xcorr as _xcorr
from seis.core import _lanes

from ._detectors import Detectors, split
from ._law import Law
from ._records import Records, whole


class Bank:
    """
    The detectors that a `Detectors` has for the instrument of ``records``. They
    run where all of their channels have records.

    Parameters
    ----------
    detectors : Detectors
        All detectors.
    records : Records
        The records of the instrument, of their sampling rate.
    fill_value : float, optional
        What the missing samples of a channel are taken as, where another one
        has some.
    """

    def __init__(
        self, detectors: Detectors, records: Records, fill_value: float | None = None
    ):
        table = detectors.table
        codes = table[["network", "station", "location", "instrument"]]
        mine = (codes == list(records.site)).all(axis=1).to_numpy()
        #: The numbers of the detectors.
        self.rows = np.flatnonzero(mine)
        if not len(self.rows):
            return
        first = table.iloc[self.rows[0]]
        if not _lanes.same_rate(np.array(records.rate), first["sampling_rate"]):
            raise ValueError(
                f"waveforms: {records.name} has {records.rate} Hz, its detectors "
                f"{first['sampling_rate']} Hz; resample the records"
            )
        self._detectors, self._records = detectors, records
        self._components = first["components"]
        self._fill = np.nan if fill_value is None else fill_value
        window = detectors.pre + detectors.post
        self.size, self.before = split(window, detectors.pre, records.rate)
        self.bases = [detectors.bases[i] for i in self.rows]
        # (waveform, channel, sample), and where those of each start and end
        self._basis = np.concatenate(self.bases)
        self._offsets = np.cumsum([0, *map(len, self.bases)], dtype=np.int64)
        # (the detectors of a station share its false alarms)
        site = (codes[["network", "station"]] == list(records.site[:2])).all(axis=1)
        self.sharing = int(site.sum())

    @property
    def thresholds(self) -> np.ndarray:
        """The statistic from which on each detector detects."""
        return self._detectors.table["threshold"].to_numpy()[self.rows]

    def log_rate(self, which, statistic):
        """The logarithm of how often noise gives a statistic of a detector (a
        day)."""
        laws = np.array(self._detectors._laws)[self.rows[which]]
        # (an event has the statistic 1 in its own records, but for rounding errors)
        return Law(*laws.T).log_rate(np.round(statistic, 9))

    def read(self, first: int, count: int) -> np.ndarray:
        """``count`` samples from ``first`` on: a row for each component of the
        detectors, NaN where nothing is to be used."""
        there = self._records.components
        # (the last row for components without any record)
        records = np.pad(
            self._records.read(first, count), ((0, 1), (0, 0)), constant_values=np.nan
        )
        data = records[[there.find(c) for c in self._components]]
        good = np.isfinite(data)
        return np.where(good, data, np.where(good.any(axis=0), self._fill, np.nan))

    def maxima(self, data: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
        """The largest statistic of each detector (a row) in bins of so many
        places of the window, and the first place of each bin."""
        start, found = [np.empty(0, dtype=np.int64)], [np.empty((len(self.rows), 0))]
        for a, b in whole(data, self.size):
            part = data[:, a : b + self.size - 1]
            found.append(_xcorr.subspace_maxima(part, self._basis, self._offsets, bins))
            start.append(a + bins * np.arange(found[-1].shape[1]))
        return np.concatenate(found, axis=1), np.concatenate(start)

    def peaks(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The places of the peaks from the thresholds on, the detector of each
        (its place in `rows`) and the statistic."""
        found = [(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), [])]
        for a, b in whole(data, self.size):
            part = data[:, a : b + self.size - 1]
            of = _xcorr.subspace_peaks(
                part, self._basis, self._offsets, self.thresholds
            )
            found.append((a + of["index"], of["detector"], of["statistic"]))
        place, which, statistic = (np.concatenate(x) for x in zip(*found, strict=True))
        return place, which, statistic
