"""The records of one instrument on one grid of samples."""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np

from seis.core import _lanes


class Records:
    """
    The channels of one instrument, read a part at a time: each of its files
    has a place on one grid of samples, so a window may cross from one file
    into the next.

    Parameters
    ----------
    lanes : _lanes.Lanes
        The lanes of the waveforms.
    site : tuple of str
        Network, station, location, and band and instrument code.
    components : dict of str to list of int
        The lanes of each component.
    """

    def __init__(self, lanes: _lanes.Lanes, site: tuple, components: dict):
        self.site = site
        self.components = "".join(sorted(components))
        self.name = ".".join(site) + f"[{self.components}]"
        self._lanes = lanes
        ordered = [
            np.array(
                sorted(components[c], key=lambda k: (lanes.start[k], -lanes.npts[k]))
            )
            for c in self.components
        ]
        #: The lanes, the row of each, and its place on the grid.
        self._lane = np.concatenate(ordered)
        self._row = np.repeat(np.arange(len(ordered)), [len(x) for x in ordered])
        first = min((x[0] for x in ordered), key=lambda k: lanes.start[k])
        # From a file to the next of its channel the recorder counted samples,
        # whatever its clock says: only there are times rounded to samples.
        places = []
        for of in ordered:
            start = np.append(lanes.start[first], lanes.start[of])
            step = lanes.step[np.append(first, of[:-1])]
            places.append(np.cumsum(np.rint(np.diff(start) / step).astype(np.int64)))
        self._first = np.concatenate(places)
        self._last = self._first + lanes.npts[self._lane]
        # Of two records that overlap the first counts up to the middle of what
        # they share: at its ends a filter has not seen what is beyond them.
        more = (np.diff(self._row) == 0) & (np.diff(self._last) > 0)
        shared = np.where(more, self._last[:-1] - self._first[1:], 0)
        self._last[:-1] -= np.maximum(shared, 0) // 2

    @property
    def rate(self) -> float:
        """Samples per second."""
        return float(self._lanes.rate[self._lane[0]])

    def index(self, times: np.ndarray) -> np.ndarray:
        """The place on the grid of each time (ns), NaN where there is no
        record."""
        lane, index = self._lanes.holding(self._lane.tolist(), times)
        order = np.argsort(self._lane)
        of = order[np.searchsorted(self._lane, lane, sorter=order) % len(order)]
        return np.where(lane >= 0, self._first[of] + index, np.nan)

    def time(self, index: int) -> np.datetime64:
        """The time of a place on the grid that has a sample."""
        k = np.flatnonzero((self._first <= index) & (index < self._last))[0]
        return self._lanes.times([index - self._first[k]], [self._lane[k]])[0]

    def read(self, first: int, count: int) -> np.ndarray:
        """``count`` samples of each channel from ``first`` on, NaN where there
        are none."""
        out = np.full((len(self.components), count), np.nan)
        begin = np.maximum(self._first, first)
        end = np.minimum(self._last, first + count)
        here = np.flatnonzero(begin < end)
        lane, at = self._lane[here], (begin - self._first)[here]
        # (what comes after this part is read again, of a patch a step makes)
        again = self._last[here] > first + count
        parts = self._lanes.read(lane, at, (end - begin)[here], again)
        for k, samples in zip(here[::-1], parts[::-1], strict=True):
            out[self._row[k], begin[k] - first : end[k] - first] = samples
        return out

    def stretches(self, size: int) -> list[tuple[int, int]]:
        """The first and the last place, of a window of ``size`` samples, in
        each part of the grid that has records, one or several channels."""
        order = np.argsort(self._first, kind="stable")
        first, last = self._first[order], np.maximum.accumulate(self._last[order])
        new = np.flatnonzero(first[1:] > last[:-1]) + 1
        starts, ends = first[np.append(0, new)], last[np.append(new - 1, len(last) - 1)]
        return [
            (a, b - size + 1)
            for a, b in zip(starts.tolist(), ends.tolist(), strict=True)
            if b - a >= size
        ]


def instruments(waveforms) -> Iterator[Records]:
    """The records of each instrument, by its codes."""
    lanes = _lanes.lanes(waveforms)
    lanes = lanes.take(lanes.npts > 0)
    lanes.check_codes(range(len(lanes)))
    lanes.rate = _lanes.equal_rates(lanes.rate)
    for site, components in sorted(lanes.by_instrument.items()):
        rates = lanes.rate[np.concatenate(list(components.values()))]
        if (rates != rates[0]).any():
            raise ValueError(
                f"waveforms: {'.'.join(site)} has records of {rates.min()} and "
                f"{rates.max()} Hz; resample them to one rate"
            )
        yield Records(lanes, site, components)


def live_runs(data: np.ndarray, size: int) -> Iterator[tuple[int, int, np.ndarray]]:
    """
    The places of a window of ``size`` samples in ``data`` (a row per channel,
    NaN for missing samples) by the channels that are there for all of it: the
    first and last place (the last not included) of each run with the same
    channels, and which they are. A channel that does not move over the window
    is as good as missing.
    """
    gone = np.isnan(data)
    # (in a still window one sample in the half of it is as the one before)
    few = data[:, :: max(size // 2, 1)]
    if not gone.any() and not (few[:, 1:] == few[:, :-1]).any():
        yield 0, data.shape[1] - size + 1, np.ones(len(data), dtype=bool)
        return
    missing = np.cumsum(gone, axis=1)
    still = np.cumsum(data[:, 1:] == data[:, :-1], axis=1)
    missing, still = (np.pad(x, ((0, 0), (1, 0))) for x in (missing, still))
    there = (missing[:, size:] == missing[:, :-size]) & (
        still[:, size - 1 :] - still[:, : 1 - size or None] < size - 1
    )
    ends = np.flatnonzero((np.diff(there) != 0).any(axis=0)) + 1
    ends = [0, *ends.tolist(), there.shape[1]]
    for first, last in itertools.pairwise(ends):
        if there[:, first].any():
            yield first, last, there[:, first]
