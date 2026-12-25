"""Windows and stacks of ambient noise correlations (`reject_windows()`,
`stack()`)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis._patch import Coord, Patch, Spool, get_coord, spool
from seis._seis import patch as _bindings
from seis.citations import cite
from seis.core import _lanes, _warn
from seis.warnings import MissingWaveformWarning

#: The dimension of the lags.
LAG = "lag_time"
#: What numpy holds NaT as.
_NAT = np.iinfo(np.int64).min
#: The samples whose statistics are computed at once.
_BLOCK = 4_000_000


@cite("bensen2007")
def reject_windows(windows, *, max_over_std: float = 10.0) -> Patch | Spool:
    """
    Leave the channels out of windows in which they recorded earthquakes or
    glitches rather than noise.

    Parameters
    ----------
    windows : Patch, Spool or anything `seis.spool()` reads
        The windows, as `seis.Spool.chunk()` cuts them, each patch of
        ``time`` and at most one other dimension. The usual level of a channel
        is the median of its standard deviations in these windows: give a month
        at a time, or each day by itself where storms last for days.
    max_over_std : float, default 10.0
        The largest sample a channel may have in a window, without its mean, as a
        multiple of its usual level. Steady noise goes too, without a warning,
        where it is 2.1 times as loud as usual (an hour at 100 Hz) to 2.5 times
        (half an hour at 5 Hz): raise it where work hours are that loud.

    Returns
    -------
    Patch or Spool
        The windows, with NaN in place of the channels left out, of which
        `correlate()` and `stack()` make nothing: a patch for a patch, else a
        spool. Those whose samples are all the same or not all finite are left
        out too, and a warning names them. Another says so where nothing is
        left.

    Examples
    --------
    ```python
    import seis
    import seis.waveform as wf

    windows = seis.spool("noise/").chunk(time=3600, align=True)
    quiet = wf.reject_windows(windows, max_over_std=10.0)
    ```

    More in the [guide](../user-guide/waveform.qmd#correlate-ambient-noise).
    """
    if not max_over_std > 0:
        raise ValueError(f"max_over_std: must be above 0, got {max_over_std}")
    of = [windows] if isinstance(windows, Patch) else spool(windows)
    lanes = _lanes.given_lanes(windows if isinstance(windows, Patch) else of)
    std, peak = np.zeros((2, len(lanes)))
    channels: dict[tuple, int] = {}
    channel = np.zeros(len(lanes), dtype=np.int64)
    ends = np.searchsorted(lanes.patch, np.arange(len(of) + 1))
    for patch, first, last in zip(of, ends[:-1], ends[1:], strict=True):
        if first == last:  # (without samples)
            continue
        std[first:last], peak[first:last] = _levels(patch)
        # (also of a channel alone in its patch)
        others = (dim for dim in patch.dims if dim != "time")
        labels = _labels(patch, _lanes._axes(patch)[1] or next(others, None))
        rows = zip(lanes.ids[first:last], labels, strict=True)
        channel[first:last] = [channels.setdefault(row, len(channels)) for row in rows]
    broken = np.isnan(std)
    usual = pd.Series(std).groupby(channel).transform("median").to_numpy()
    loud = peak > max_over_std * usual
    names = [code if code.strip(".") else str(label) for code, label in channels]
    _warn.warn_events(
        MissingWaveformWarning,
        "left out of windows, for samples that are all the same or not all finite",
        [
            f"{names[channel[k]]} at {lanes.times([0], [k]).astype('M8[s]')[0]}"
            for k in np.flatnonzero(broken)
        ],
        noun="channel(s)",
    )
    out = broken | loud
    if loud.any() and out.all():
        what = f"no channel is left in any window, with max_over_std={max_over_std}"
        _warn.warn(MissingWaveformWarning, what)
    made = [
        _without(patch, out[first:last]) if out[first:last].any() else patch
        for patch, first, last in zip(of, ends[:-1], ends[1:], strict=True)
    ]
    return made[0] if isinstance(windows, Patch) else Spool(made)


def _levels(patch: Patch) -> np.ndarray:
    """The standard deviation and the largest sample without the mean of each
    channel, NaN for samples that are all the same or not all finite."""
    rows = _lanes._rows(patch, {})
    out = np.zeros((2, len(rows)))
    size = max(_BLOCK // rows.shape[1], 1)
    for first in range(0, len(rows), size):
        block = rows[first : first + size]
        with np.errstate(invalid="ignore"):  # (NaN and infinity give NaN)
            mean = block.mean(axis=1, dtype=np.float64)
            top, bottom = block.max(axis=1), block.min(axis=1)
            std = block.std(axis=1, dtype=np.float64)
            peak = np.maximum(top - mean, mean - bottom)
        out[:, first : first + size] = std, peak
        out[:, first : first + size][:, (top == bottom) | ~np.isfinite(std)] = np.nan
    return out


def _labels(patch: Patch, dim: str | None) -> list:
    """Those along a dimension: their places where it has none."""
    if dim is None or patch.get_coord(dim)._raw.is_blank:
        return list(range(1 if dim is None else patch.shape[patch.get_axis(dim)]))
    return np.asarray(patch.get_array(dim)).tolist()


def _without(patch: Patch, channels: np.ndarray) -> Patch:
    """The patch with NaN for these channels, once its samples are used."""
    dtype = "float32" if patch.dtype == np.float32 else "float64"
    axis = patch.get_axis("time")

    def run(data: np.ndarray) -> np.ndarray:
        made = np.array(data, dtype=dtype)
        np.atleast_2d(np.moveaxis(made, axis, -1))[channels] = np.nan
        return made

    attrs = {name: v for name, v in patch.attrs.items() if name != "data_id"}
    return Patch._of(patch._raw.computed("reject_windows", attrs, dtype, run))


@cite("bensen2007")
def stack(
    correlations,
    *,
    window_length: float | None = None,
    window_step: float | None = None,
) -> Spool:
    """
    The mean of the correlations of many windows, pair by pair: of all, or of
    those of each day or 30 days.

    Parameters
    ----------
    correlations : Patch, Spool or anything `seis.spool()` reads
        The correlations of each window, as `seis.Spool.correlate()` makes
        them, all at the same lags. They are read or computed one window at
        a time.
    window_length : float, optional
        Make a stack for each period of this length (s), such as 86400 for a day;
        one stack of all without it.
    window_step : float, optional
        From the start of one period to that of the next (s), `window_length`
        without it. Periods with a shorter step overlap.

    Returns
    -------
    Spool
        A patch for each period that has a correlation, in order, with all pairs
        of channels that it has. The coordinates ``time_min`` and ``time_max`` are
        the first and the last sample that went into each pair, and ``n_windows``
        how many correlations did; a pair without any is NaN. A warning says
        in how many periods all those of a pair were left out.

    Examples
    --------
    ```python
    import seis
    import seis.waveform as wf

    windows = seis.spool("noise/").chunk(time=3600, align=True)
    windows = windows.concatenate(seed_id=None).whiten(time=(0.08, 0.1, 1.5, 1.7))
    pairs = windows.correlate(seed_id=None, max_lag=60.0)
    whole = wf.stack(pairs)[0]
    five_days = wf.stack(pairs, window_length=5 * 86400, window_step=86400)
    ```

    More in the [guide](../user-guide/waveform.qmd#correlate-ambient-noise).
    """
    if window_step is not None and window_length is None:
        raise ValueError("window_step: needs the window_length, such as 86400")
    for name, value in (("window_length", window_length), ("window_step", window_step)):
        if value is not None and not 0 < value < math.inf:
            raise ValueError(f"{name}: must be above 0 s, got {value}")
    of = spool(correlations)
    _warn.if_none(of, "correlations: there are none", MissingWaveformWarning)
    windows = sorted(_windows(of, window_length is not None), key=lambda w: w.start)
    periods: dict[int, list[_Window]] = {}
    for window in windows:
        for n in _periods(window.start, windows[0].start, window_length, window_step):
            periods.setdefault(n, []).append(window)
            window.periods.append(n)
    made, lost = [], []
    for n, (patch, without) in _stacks(of, windows, periods):
        made.append(patch)
        if without:
            lost.append(n)
    if lost:
        first = np.datetime64(periods[lost[0]][0].start, "ns").astype("M8[s]")
        where = f" in {len(lost)} of {len(made)} periods, first from {first} on"
        _warn.warn(
            MissingWaveformWarning,
            f"every window of some pairs was left out{where if window_length else ''}: "
            "their stacks are NaN, with n_windows 0",
        )
    return Spool(made)


def _periods(
    start: int, earliest: int, length: float | None, step: float | None
) -> range:
    """The numbers of the periods in which a window starts."""
    if length is None:
        return range(1)
    within, every = round(length * 1e9), round((step or length) * 1e9)
    first = max((start - within) // every + 1, earliest // every)
    return range(first, start // every + 1)


class _Window(NamedTuple):
    """The correlations of one window of `stack()`, without their samples."""

    #: Its place in the spool.
    at: int
    #: Its first sample (ns since 1970), later by as much as `chunk()` lets
    #: one come before its window; 0 where no periods are asked for.
    start: int
    #: The labels along each dimension but that of the lags.
    labels: tuple[tuple, ...]
    #: The numbers of the periods that it is in.
    periods: list[int]


def _windows(of: Spool, dated: bool) -> Iterator[_Window]:
    """Those of correlations at the same lags, and ``dated`` with a start."""
    dims, lags = (), (0, 0.0, 0.0)
    for at, patch in enumerate(of):
        if LAG not in patch.dims or patch.ndim < 2:
            raise ValueError(
                f"correlations[{at}]: must be those of seis.Spool.correlate() along "
                f"time, got a patch of {', '.join(patch.dims)}"
            )
        coord = patch.get_coord(LAG)
        ends = np.array([coord.min(), coord.max()])
        ends = ends / np.timedelta64(1, "s") if ends.dtype.kind == "m" else ends
        here = len(coord), float(ends[0]), float(ends[1])
        if not at:
            dims, lags = patch.dims, here
        if patch.dims != dims:
            raise ValueError(
                f"correlations[{at}]: must have the dimensions of the first, "
                f"{', '.join(dims)}, got {', '.join(patch.dims)}"
            )
        off = max(abs(here[1] - lags[1]), abs(here[2] - lags[2]))
        if here[0] != lags[0] or off * (lags[0] - 1) > 0.01 * (lags[2] - lags[1]):
            raise ValueError(
                f"correlations[{at}]: must be at the lags of the first, {lags[0]} "
                f"from {lags[1]:g} to {lags[2]:g} s, got {here[0]} from "
                f"{here[1]:g} to {here[2]:g} s"
            )
        # (distances are computed anew in each window, and off by rounding)
        labels = {
            dim: tuple(
                round(label, 6) if isinstance(label, float) else label
                for label in _labels(patch, dim)
            )
            for dim in dims
            if dim != LAG
        }
        for dim, held in labels.items():
            if len(set(held)) < len(held):
                twice = next(label for label in held if held.count(label) > 1)
                raise ValueError(
                    f"correlations[{at}]: must have each label of {dim} once, to "
                    f"tell the pairs, got {twice} twice; correlate by the ids, as "
                    "seed_id=None"
                )
        start = 0
        if dated:
            if "n_windows" in patch.coords:
                raise ValueError(
                    "window_length: must be given for the correlations of the windows "
                    f"themselves, got a stack in correlations[{at}]"
                )
            starts = _of_pairs(patch, "time_min")
            if starts is None:
                raise ValueError(
                    "window_length: the correlations have no time_min, as those of "
                    "seis.Spool.correlate() along dates have"
                )
            interval = (lags[2] - lags[1]) / max(lags[0] - 1, 1)
            start = int(starts.min()) + round(_bindings.SAME_TIME * interval * 1e9)
        yield _Window(at, start, tuple(labels.values()), [])


def _of_pairs(patch: Patch, name: str) -> np.ndarray | None:
    """The whole numbers of a coordinate of each pair, or of all of them (times
    in ns since 1970); None without it."""
    on = patch.coords.dim_map.get(name)
    if on is None:
        return None
    values = np.asarray(patch.get_array(name))
    if values.dtype.kind == "M":
        values = values.astype("M8[ns]").view(np.int64)
    sizes = {k: n for k, n in zip(patch.dims, patch.shape, strict=True) if k != LAG}
    # (its dimensions keep their order when those of the patch are turned)
    values = values.transpose([on.index(dim) for dim in sizes if dim in on])
    return np.broadcast_to(values, list(sizes.values()))


def _stacks(
    of: Spool, windows: list[_Window], periods: dict[int, list[_Window]]
) -> Iterator[tuple[int, tuple[Patch, bool]]]:
    """The number and the `_Stack.mean()` of each period, in order; each window
    is read once, and no two are held."""
    begun: dict[int, _Stack] = {}
    for window in windows:
        if not window.periods:
            continue
        patch = of[window.at]
        for n in window.periods:
            if n not in begun:
                begun[n] = _Stack(of, periods[n])
            begun[n].add(patch, window)
            if periods[n][-1] is window:
                yield n, begun.pop(n).mean()


class _Stack:
    """The sums of the windows of a period, and what they are made of."""

    def __init__(self, of: Spool, windows: list[_Window]):
        first = of[windows[0].at]
        self.dims, self.axis = first.dims, first.get_axis(LAG)
        self.pairs = tuple(dim for dim in self.dims if dim != LAG)
        self.dtype = first.dtype
        self.attrs = {k: v for k, v in first.attrs.items() if k != "data_id"}
        self.coords = {
            name: (first.coords.dim_map[name], coord)
            for name, coord in first.coords.items()
        }
        #: The places of the labels of each window among all, by dimension.
        self.places = [
            self._joined(of, dim, {w.labels[k]: w.at for w in reversed(windows)})
            for k, dim in enumerate(self.pairs)
        ]
        shape = [len(self.coords[dim][1]) for dim in self.dims]
        self.sum = np.zeros(shape)
        del shape[self.axis]
        self.count = np.zeros(shape, dtype=np.int64)
        #: Whether a window has the pair, left out of it or not.
        self.given = np.zeros(shape, dtype=bool)
        self.start = np.full(shape, np.iinfo(np.int64).max)
        self.end = np.full(shape, _NAT)
        self.dated = "time_min" in first.coords

    def _joined(
        self, of: Spool, dim: str, held: dict[tuple, int]
    ) -> dict[tuple, np.ndarray]:
        """The places of the labels along ``dim`` of windows, of which
        ``held`` has one with each, among those of all: sorted, or as they are
        where all windows have the same. The coordinates along it follow."""
        if len(held) == 1:
            return {labels: np.arange(len(labels)) for labels in held}
        found: dict = {}
        for labels, at in sorted(held.items(), key=lambda of: of[1]):
            for i, label in enumerate(labels):
                found.setdefault(label, (at, i))
        order = {label: place for place, label in enumerate(sorted(found))}
        patches = {at: of[at] for at in held.values()}
        for name, (on, coord) in list(self.coords.items()):
            if dim not in on:
                continue
            maps = [patch.coords.dim_map.get(name) for patch in patches.values()]
            if on != (dim,) or any(other != on for other in maps):
                del self.coords[name]
                continue
            values = {at: np.asarray(p.get_array(name)) for at, p in patches.items()}
            made = [values[at][i] for at, i in map(found.__getitem__, order)]
            self.coords[name] = on, _coordinate(made, coord)
        return {labels: np.array([order[x] for x in labels]) for labels in held}

    def add(self, patch: Patch, window: _Window) -> None:
        """Add the pairs of a window that are finite."""
        data = patch.data
        self.dtype = np.result_type(self.dtype, data.dtype)
        self.attrs = {k: v for k, v in self.attrs.items() if patch.attrs.get(k) == v}
        good = np.isfinite(data.sum(axis=self.axis, dtype=np.float64))
        count = _of_pairs(patch, "n_windows")
        if count is None:
            count = np.ones_like(self.count, shape=good.shape)
        else:  # (a stack counts as its windows)
            data = data * np.expand_dims(count, self.axis)
        start, end = (_of_pairs(patch, name) for name in ("time_min", "time_max"))
        at = [of[x] for of, x in zip(self.places, window.labels, strict=True)]
        pairs = np.ix_(*at)
        self.count[pairs] += np.where(good, count, 0)
        self.given[pairs] |= count > 0
        if start is not None and end is not None:
            most = np.iinfo(np.int64).max
            start, end = np.where(good, start, most), np.where(good, end, _NAT)
            self.start[pairs] = np.minimum(self.start[pairs], start)
            self.end[pairs] = np.maximum(self.end[pairs], end)
        good = np.expand_dims(good, self.axis)
        if good.size == self.count.size and all((np.diff(x) == 1).all() for x in at):
            np.add(self.sum, data, out=self.sum, where=good)
        else:
            at.insert(self.axis, np.arange(data.shape[self.axis]))
            self.sum[np.ix_(*at)] += np.where(good, data, 0.0)

    def mean(self) -> tuple[Patch, bool]:
        """The stack, and whether some pair was left out of all its windows."""
        without = bool((self.given & (self.count == 0)).any())
        with np.errstate(invalid="ignore"):  # (NaN without a window)
            self.sum /= np.expand_dims(self.count, self.axis)
        coords = self.coords | {"n_windows": (self.pairs, self.count)}
        if self.dated:
            self.start[self.count == 0] = _NAT
            for name, times in (("time_min", self.start), ("time_max", self.end)):
                coords[name] = self.pairs, times.view("M8[ns]")
        made = Patch(self.sum.astype(self.dtype), coords, self.dims, self.attrs)
        return made, without


def _coordinate(labels: list, like: Coord) -> list | Coord:
    """The coordinate of these labels, in the units of ``like``."""
    if like._raw.is_text:
        return labels
    made = np.array(labels)
    # (the units of times are their dtype's)
    return get_coord(made, units=None if made.dtype.kind in "mM" else like.units)
