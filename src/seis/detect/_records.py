"""The records of one instrument on one grid of samples."""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np

from seis.core import _lanes

#: So many equal samples in a row are of a channel that stands still, or as
#: many as a window has if that is fewer. Noise of 0.3 counts gives 200 less
#: than once a year at 100 Hz.
STILL = 200
#: Samples of this share of the largest are 0: what a filter leaves of a
#: channel that stands still falls below it in some seconds, and no digitizer
#: has as large a range.
NOTHING = 1e-12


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
        """The place on the grid of each time (ns), NaN for one before all
        records. One between two files is so far behind the end of the first."""
        lane, index = self._lanes.holding(self._lane.tolist(), times)
        order = np.argsort(self._lane)
        of = order[np.searchsorted(self._lane, lane, sorter=order) % len(order)]
        ends = self._lanes.end[self._lane]
        order = np.argsort(ends, kind="stable")
        before = order[np.searchsorted(ends[order], times) - 1]
        since = (times - ends[before]) / 1e9 * self.rate
        last = self._first[before] + self._lanes.npts[self._lane[before]] - 1
        beyond = np.where(times > ends.min(), last + since, np.nan)
        return np.where(lane >= 0, self._first[of] + index, beyond)

    def time(self, index: int) -> np.datetime64:
        """The time of a place on the grid that has a sample."""
        k = np.flatnonzero((self._first <= index) & (index < self._last))[0]
        return self._lanes.times([index - self._first[k]], [self._lane[k]])[0]

    def read(self, first: int, count: int, size: int) -> np.ndarray:
        """``count`` samples of each channel from ``first`` on, for windows of
        ``size`` samples: NaN where there are none or the channel stands
        still."""
        still = min(STILL, size)
        # (so that a run of equal samples is seen that begins before or ends
        # after these)
        first, count = first - still, count + 2 * still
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
        out[~np.isfinite(out)] = np.nan
        for x in out:
            large = np.abs(x)
            x[large < NOTHING * np.fmax.reduce(large)] = 0.0
            x[_equal(x, still)] = np.nan
        return out[:, still:-still]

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


def _equal(x: np.ndarray, length: int) -> np.ndarray:
    """Which samples are in a row of at least ``length`` that are equal."""
    few = x[:: length // 2]  # (two of them are in such a row)
    if not (few[1:] == few[:-1]).any():
        return np.zeros(len(x), dtype=bool)
    same = np.cumsum(np.append(0, x[1:] == x[:-1]))
    starts = same[length - 1 :] - same[: 1 - length] == length - 1
    so_far = np.cumsum(np.concatenate([[0], starts, np.zeros(length - 1, dtype=int)]))
    return so_far[1:] > np.append(np.zeros(length - 1, dtype=int), so_far[:-length])


def live_runs(data: np.ndarray, size: int) -> Iterator[tuple[int, int, np.ndarray]]:
    """
    The places of a window of ``size`` samples in ``data`` (a row per channel,
    NaN for missing samples) by the channels that are there for all of it: the
    first and last place (the last not included) of each run with the same
    channels, and which they are.
    """
    gone = np.isnan(data)
    if not gone.any():
        yield 0, data.shape[1] - size + 1, np.ones(len(data), dtype=bool)
        return
    missing = np.pad(np.cumsum(gone, axis=1), ((0, 0), (1, 0)))
    there = missing[:, size:] == missing[:, :-size]
    ends = np.flatnonzero((np.diff(there) != 0).any(axis=0)) + 1
    ends = [0, *ends.tolist(), there.shape[1]]
    for first, last in itertools.pairwise(ends):
        if there[:, first].any():
            yield first, last, there[:, first]
