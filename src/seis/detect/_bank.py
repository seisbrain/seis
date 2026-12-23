"""The detectors of one instrument, as the kernel takes them."""

from __future__ import annotations

import itertools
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
    #: detect: none before `set_thresholds()`.
    laws: list[Law]
    thresholds: np.ndarray

    def maxima(self, data: np.ndarray, places: int) -> np.ndarray:
        """The largest statistic of each in each of so many places of the
        window."""
        return _xcorr.subspace_maxima(data, self.basis, self.offsets, places)

    def peaks(self, data: np.ndarray) -> dict[str, np.ndarray]:
        """The peaks from the thresholds on."""
        return _xcorr.subspace_peaks(data, self.basis, self.offsets, self.thresholds)


def channel_sets(count: int) -> list[np.ndarray]:
    """Each set of so many channels that is not empty: whether it has each."""
    sets = itertools.product([True, False], repeat=count)
    return [np.array(live) for live in sets if any(live)]


def letters(components: str, live: np.ndarray) -> str:
    """The components that are there."""
    return "".join(itertools.compress(components, live))


def on_channels(basis: np.ndarray, live: np.ndarray) -> np.ndarray:
    """What waveforms are on some of their channels, orthonormal again; none if
    they have nothing there."""
    if live.all():
        return basis
    part = basis[:, live]
    _, singular, rows = np.linalg.svd(part.reshape(len(part), -1), full_matrices=False)
    return rows[singular > 1e-3].reshape(-1, *part.shape[1:])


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
        self._rate = table["false_alarm_rate"].to_numpy() / self.sharing
        noise = detectors.noise[detectors.noise["detector"].isin(self.rows)]
        self._laws = {
            (row.detector, row.components): Law(
                row.log_scale,
                row.n_dimensions / 2,
                (row.dimension - row.n_dimensions) / 2,
            )
            for row in noise.itertuples()
        }

    def read(self, first: int, places: int) -> np.ndarray:
        """The records for so many places of the window from ``first`` on: a
        row for each component of the detectors, NaN where there is none."""
        data = self._records.read(first, places + self.size - 1, self.size)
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
        bases = {i: on_channels(self._of.bases[i], live) for i in self.rows.tolist()}
        kept = [i for i, basis in bases.items() if len(basis)]
        on = letters(self.components, live)
        laws = [self._laws[i, on] for i in kept] if self._laws else []
        thresholds = [
            law.level(rate) for law, rate in zip(laws, self._rate[kept], strict=False)
        ]
        return Tuned(
            np.array(kept, dtype=np.int64),
            np.concatenate([np.empty((0, live.sum(), self.size)), *bases.values()]),
            np.cumsum([0, *(len(bases[i]) for i in kept)], dtype=np.int64),
            laws,
            np.array(thresholds),
        )
