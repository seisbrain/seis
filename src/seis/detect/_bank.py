"""The detectors of one instrument, as the kernel takes them."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from seis._seis import xcorr as _xcorr
from seis.core import _lanes

from ._detectors import Detectors, split
from ._law import Law
from ._records import Records


class Tuned(NamedTuple):
    """Detectors on some of their channels."""

    #: Their numbers, their waveforms one after the other (waveform, channel,
    #: sample), and where those of each start and end.
    detectors: np.ndarray
    basis: np.ndarray
    offsets: np.ndarray
    #: How often noise gives a statistic, and the statistics from which on they
    #: detect.
    laws: list[Law]
    thresholds: np.ndarray

    def maxima(self, data: np.ndarray, places: int) -> np.ndarray:
        """The largest statistic of each in each of so many places of the
        window."""
        return _xcorr.subspace_maxima(data, self.basis, self.offsets, places)

    def peaks(self, data: np.ndarray) -> dict[str, np.ndarray]:
        """The peaks from the thresholds on."""
        return _xcorr.subspace_peaks(data, self.basis, self.offsets, self.thresholds)


class Bank:
    """
    The detectors that a `Detectors` has for the instrument of ``records``.

    Parameters
    ----------
    detectors : Detectors
        All detectors.
    records : Records
        The records of the instrument, of their sampling rate.
    """

    def __init__(self, detectors: Detectors, records: Records):
        table = detectors.table
        codes = table[["network", "station", "location", "instrument"]]
        mine = (codes == list(records.site)).all(axis=1).to_numpy()
        self.rows = np.flatnonzero(mine)
        self._of, self._records = detectors, records
        self._tuned: dict[bytes, Tuned] = {}
        if not len(self.rows):
            return
        first = table.iloc[self.rows[0]]
        if not _lanes.same_rate(np.array(records.rate), first["sampling_rate"]):
            raise ValueError(
                f"waveforms: {records.name} has {records.rate} Hz, its detectors "
                f"{first['sampling_rate']} Hz; resample the records"
            )
        self.components: str = first["components"]
        window = detectors.pre + detectors.post
        self.size, self.before = split(window, detectors.pre, records.rate)
        # (the detectors of a station share its false alarms)
        site = (codes[["network", "station"]] == list(records.site[:2])).all(axis=1)
        self.sharing = int(site.sum())

    def read(self, first: int, places: int) -> np.ndarray:
        """The records for so many places of the window from ``first`` on: a
        row for each component of the detectors, NaN where there is none."""
        data = self._records.read(first, places + self.size - 1)
        out = np.full((len(self.components), data.shape[1]), np.nan)
        for row, component in enumerate(self.components):
            if component in self._records.components:
                out[row] = data[self._records.components.index(component)]
        return out

    def tuned(self, live: np.ndarray) -> Tuned:
        """The detectors on these of their channels."""
        found = self._tuned.get(live.tobytes())
        if found is None:
            found = self._tuned[live.tobytes()] = self._tune(live)
        return found

    def _tune(self, live: np.ndarray) -> Tuned:
        table, kept, bases, laws = self._of.table, [], [], []
        for i in self.rows.tolist():
            basis = self._of.bases[i]
            row = table.iloc[i]
            a = len(basis) / 2
            law = Law(row["noise_log_scale"], a, row["noise_dimension"] / 2 - a)
            if not live.all():
                # What the waveforms are on these channels, orthonormal again.
                part = basis[:, live].reshape(len(basis), -1)
                _, singular, part = np.linalg.svd(part, full_matrices=False)
                part = part[singular > 1e-3]
                if not len(part):
                    continue
                basis = part.reshape(len(part), -1, basis.shape[-1])
                law = law.of_channels(live.mean(), len(part))
            kept.append(i)
            bases.append(basis)
            laws.append(law)
        share = table["false_alarm_rate"].iloc[kept].to_numpy() / self.sharing
        # (none yet before `set_thresholds()`)
        thresholds = [
            law.level(r) if r > 0 else np.nan
            for law, r in zip(laws, share, strict=True)
        ]
        return Tuned(
            np.array(kept, dtype=np.int64),
            np.concatenate(bases)
            if bases
            else np.empty((0, int(live.sum()), self.size)),
            np.cumsum([0, *map(len, bases)], dtype=np.int64),
            laws,
            np.array(thresholds),
        )
