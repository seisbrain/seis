"""Windows and stacks of ambient noise correlations (`reject_windows()`,
`stack()`)."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis._patch import Coord, Patch, Spool, get_coord, spool
from seis.citations import cite
from seis.core import _lanes, _warn
from seis.core.select import NSLC
from seis.warnings import ChannelSkippedWarning

#: The dimension of the lags.
LAG = "lag_time"
#: What numpy holds NaT as.
_NAT = np.iinfo(np.int64).min
#: The samples whose statistics are computed at once.
_BLOCK = 4_000_000


@cite("bensen2007")
def reject_windows(
    windows, *, max_over_std: float = 10.0, min_fraction: float | None = None
) -> Patch | Spool:
    """
    Leave the channels out of windows in which they recorded earthquakes or
    glitches rather than noise.

    Each channel is judged by itself, against its own usual level: the median
    of the standard deviation over its windows that are not left out for
    another reason.

    Parameters
    ----------
    windows : Patch, Spool or anything `seis.spool()` reads
        The windows, as `seis.Spool.chunk()` cuts them, each patch of
        ``time`` and at most one other dimension.
    max_over_std : float, default 10.0
        The largest sample a channel may have in a window, as a multiple of
        its usual level; its mean there is removed first.
    min_fraction : float, optional
        The least part (0 to 1) of the samples of the longest window that must
        be there and not zero, for records whose gaps were filled with zeros.

    Returns
    -------
    Patch or Spool
        The windows, with NaN in place of the channels left out, of which
        `correlate()` and `stack()` make nothing: a patch for a patch, else a
        spool.

    Warns
    -----
    ChannelSkippedWarning
        For the channels left out of windows, one for each reason: a sample
        above `max_over_std`, too few samples, and samples that are all the
        same or not all finite.

    Notes
    -----
    Records without a filter have their usual level from the strongest band,
    often the microseisms, above which few earthquakes stand. Filter them
    first, as with ``windows.pass_filter(time=(0.1, 1.0))``, where it matters.

    The samples are read here, a patch at a time, and again when the
    windows are used.

    Examples
    --------
    ```python
    import seis
    import seis.waveform as wf

    windows = seis.spool("noise/").chunk(time=3600, align=True)
    quiet = wf.reject_windows(windows, max_over_std=10.0)
    ```
    """
    if not max_over_std > 0:
        raise ValueError(f"max_over_std: must be above 0, got {max_over_std}")
    if min_fraction is not None and not 0 < min_fraction <= 1:
        raise ValueError(f"min_fraction: must be above 0 up to 1, got {min_fraction}")
    of = [windows] if isinstance(windows, Patch) else spool(windows)
    lanes = _lanes.lanes(windows if isinstance(windows, Patch) else of)
    std, peak, held = np.zeros((3, len(lanes)))
    channels: dict[tuple, int] = {}
    channel = np.zeros(len(lanes), dtype=np.int64)
    ends = np.searchsorted(lanes.patch, np.arange(len(of) + 1))
    for patch, first, last in zip(of, ends[:-1], ends[1:], strict=True):
        if first == last:  # (without samples)
            continue
        std[first:last], peak[first:last], held[first:last] = _levels(patch)
        # (also of a channel alone in its patch)
        others = (dim for dim in patch.dims if dim != "time")
        labels = _labels(patch, _lanes._axes(patch)[1] or next(others, None))
        rows = zip(lanes.ids[first:last], labels, strict=True)
        channel[first:last] = [channels.setdefault(row, len(channels)) for row in rows]
    broken = ~np.isfinite(std)
    short = np.zeros(len(lanes), dtype=bool)
    if min_fraction is not None and len(lanes):
        short = ~broken & (held < min_fraction * lanes.npts.max())
    good = ~(broken | short)
    usual = pd.Series(np.where(good, std, np.nan)).groupby(channel)
    loud = good & (peak > max_over_std * usual.transform("median").to_numpy())
    names = [code if code.strip(".") else str(label) for code, label in channels]
    for which, why in (
        (loud, f"samples above {max_over_std:g} times the usual level"),
        (short, f"less than {min_fraction} of the samples, or too many zeros"),
        (broken, "samples that are all the same or not all finite"),
    ):
        _warn.warn_events(
            ChannelSkippedWarning,
            f"left out of windows, for {why}",
            [
                f"{names[channel[k]]} at {lanes.times([0], [k]).astype('M8[s]')[0]}"
                for k in np.flatnonzero(which)
            ],
            noun="channel(s)",
        )
    out = ~good | loud
    made = [
        _without(patch, out[first:last]) if out[first:last].any() else patch
        for patch, first, last in zip(of, ends[:-1], ends[1:], strict=True)
    ]
    return made[0] if isinstance(windows, Patch) else Spool(made)


def _levels(patch: Patch) -> np.ndarray:
    """The standard deviation (NaN for samples that are all the same or not all
    finite), the largest sample without the mean, and the number of samples
    that are not zero, of each channel."""
    rows = _lanes._rows(patch, {})
    out = np.zeros((3, len(rows)))
    size = max(_BLOCK // rows.shape[1], 1)
    for first in range(0, len(rows), size):
        block = rows[first : first + size]
        with np.errstate(invalid="ignore"):  # (NaN and infinity give NaN)
            mean = block.mean(axis=1, dtype=np.float64)
            top, bottom = block.max(axis=1), block.min(axis=1)
            std = block.std(axis=1, dtype=np.float64)
            std[top == bottom] = np.nan
            peak = np.maximum(top - mean, mean - bottom)
        here = slice(first, first + size)
        out[:, here] = std, peak, np.count_nonzero(block, axis=1)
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
    length: float | None = None,
    step: float | None = None,
    method: str = "linear",
) -> Spool:
    """
    Average the correlations of many windows, pair by pair.

    A pair is found by its two labels, such as the SEED ids of its channels,
    not by its place, so windows may lack stations or have them in any order.
    Distances along a fibre are the same within a millionth of their spacing.

    Parameters
    ----------
    correlations : Patch, Spool or anything `seis.spool()` reads
        The correlations of each window, as `seis.Spool.correlate()` makes
        them, all at the same lags. They are read or computed one window at
        a time.
    length : float, optional
        Make a stack for each period of this length (s), for changes over
        time; one stack of all without it.
    step : float, optional
        From the start of one period to that of the next (s), `length`
        without it. Periods with a shorter step overlap.
    method : {"linear"}
        ``"linear"`` is the mean.

    Returns
    -------
    Spool
        A patch for each period that has a window, in order, with all the
        pairs of its windows. A pair without a window there, or of channels
        that are not finite in all of them, is NaN. The coordinates
        ``starttime`` and ``endtime`` are the first and the last sample that
        went into each pair, and ``n_windows`` how many windows did;
        ``last_starttime`` is when the last window of the period starts.

    Raises
    ------
    ValueError
        For patches without ``lag_time`` or at other lags; labels that do not
        tell the channels apart, as two of the code ``HHZ``; and periods of
        correlations without a ``starttime``, or that cut through a stack.

    Notes
    -----
    Periods start at whole multiples of `step` from 1970-01-01 (UTC), the
    first at or before the first window. A window belongs to those in which
    it starts. The last periods may reach past the last window and hold
    fewer of them, as ``n_windows`` says.

    Stacks can be stacked again: each counts as the windows that it holds.
    The new `length` and `step` must be whole multiples of the old `length`,
    so that no stack is in two periods.

    The labels along a fibre are distances: stack each fibre by itself, as
    those of two would count as the same channels.

    Examples
    --------
    ```python
    import seis
    import seis.waveform as wf

    windows = seis.spool("noise/").chunk(time=3600, align=True)
    windows = windows.concatenate(seed_id=None).whiten(time=(0.08, 0.1, 1.5, 1.7))
    pairs = windows.correlate(seed_id=None, max_lag=60.0)
    whole = wf.stack(pairs)[0]
    five_days = wf.stack(pairs, length=5 * 86400, step=86400)
    ```
    """
    if method != "linear":
        raise ValueError(f"method: must be 'linear', got {method!r}")
    if step is not None and length is None:
        raise ValueError("step: needs the length of the periods, as length=86400")
    for name, value in (("length", length), ("step", step)):
        if value is not None and not 0 < value < math.inf:
            raise ValueError(f"{name}: must be above 0 s, got {value}")
    of = spool(correlations)
    windows = _matched(list(_windows(of, length is not None)))
    windows.sort(key=lambda w: w.start)
    periods: dict[int, list[_Window]] = {}
    for window in windows:
        first, last = (
            _periods(start, windows[0].start, length, step)
            for start in (window.start, window.last)
        )
        if first != last:
            starts = np.array([window.start, window.last], "M8[ns]").astype("M8[s]")
            raise ValueError(
                f"length: must be a whole multiple of the length that the stacks were "
                f"made with, and step too, got {length:g} s, which cuts through "
                f"correlations[{window.at}] of windows that start from {starts[0]} to "
                f"{starts[1]}"
            )
        for n in first:
            periods.setdefault(n, []).append(window)
            window.periods.append(n)
    return Spool(list(_stacks(of, windows, periods)))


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

    #: Its place in the spool, and its first sample (ns since 1970); of a
    #: stack also that of its last window.
    at: int
    start: int
    last: int
    #: The labels along each dimension but that of the lags.
    labels: tuple[tuple, ...]
    #: The numbers of the periods that it is in.
    periods: list[int]


def _windows(of: Spool, dated: bool) -> Iterator[_Window]:
    """Those of correlations at the same lags, and ``dated`` with a start:
    stacks of no window have none."""
    dims, lags = (), (0, 0.0, 0.0)
    codes: dict[tuple, str] = {}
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
        labels = {dim: tuple(_labels(patch, dim)) for dim in dims if dim != LAG}
        for dim, held in labels.items():
            _check_channels(patch, at, dim, held, codes)
        starts = _of_pairs(patch, "starttime")
        if starts is None and dated:
            raise ValueError(
                "length: the correlations have no starttime, as those of "
                "seis.Spool.correlate() along dates have"
            )
        start = last = _NAT
        if starts is not None and (starts != _NAT).any():
            start = last = int(starts[starts != _NAT].min())
            if (lasts := _of_pairs(patch, "last_starttime")) is not None:
                last = int(lasts.max())
        elif dated:
            continue
        yield _Window(at, start, last, tuple(labels.values()), [])


def _check_channels(
    patch: Patch, at: int, dim: str, labels: tuple, codes: dict[tuple, str]
) -> None:
    """``ValueError`` where the labels along ``dim`` do not tell the channels
    apart, in this window or from those of the others (``codes``)."""
    if len(set(labels)) < len(labels):
        twice = next(label for label in labels if labels.count(label) > 1)
        raise ValueError(
            f"correlations[{at}]: must have each label of {dim} once, to tell the "
            f"pairs, got {twice} twice; correlate by the ids, as seed_id=None"
        )
    names = [name for name in NSLC if patch.coords.dim_map.get(name) == (dim,)]
    held = [np.asarray(patch.get_array(name)).tolist() for name in names]
    for label, *of in zip(labels, *held, strict=True) if held else ():
        code = ".".join(map(str, of))
        before = codes.setdefault((dim, label), code)
        if code != before:
            raise ValueError(
                f"correlations[{at}]: {dim} {label} must be the same channel in all, "
                f"got {code} after {before}; correlate by the ids, as seed_id=None"
            )


def _matched(windows: list[_Window]) -> list[_Window]:
    """The windows with one number for distances that differ by rounding, as
    those of the sources along a fibre may."""
    numbers = {
        labels: np.array(labels)
        for window in windows
        for labels in window.labels
        if labels and isinstance(labels[0], float)
    }
    if not numbers:
        return windows
    apart = [np.diff(np.sort(x)).min() for x in numbers.values() if len(x) > 1]
    every = np.unique(np.concatenate(list(numbers.values())))
    near = np.diff(every, prepend=-np.inf) <= 1e-6 * min(apart, default=0.0)
    first = every[~near]
    one = {
        labels: tuple(first[np.searchsorted(first, x, side="right") - 1].tolist())
        for labels, x in numbers.items()
    }
    return [
        window._replace(labels=tuple(one.get(of, of) for of in window.labels))
        for window in windows
    ]


def _of_pairs(patch: Patch, name: str) -> np.ndarray | None:
    """The whole numbers of a coordinate of each pair, or of all of them (times
    in ns since 1970); None without it."""
    pairs = [dim for dim in patch.dims if dim != LAG]
    on = patch.coords.dim_map.get(name)
    if on is None or not set(on) <= set(pairs):
        return None
    values = np.asarray(patch.get_array(name))
    if values.dtype.kind == "M":
        values = values.astype("M8[ns]").view(np.int64)
    # (its dimensions keep their order when those of the patch are turned)
    held = [dim for dim in pairs if dim in on]
    values = values.transpose([on.index(dim) for dim in held])
    sizes = dict(zip(patch.dims, patch.shape, strict=True))
    values = values.reshape([sizes[dim] if dim in on else 1 for dim in pairs])
    return np.broadcast_to(values, [sizes[dim] for dim in pairs])


def _stacks(
    of: Spool, windows: list[_Window], periods: dict[int, list[_Window]]
) -> Iterator[Patch]:
    """The stack of each period, in order; each window is read once, and no
    two are held."""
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
                yield begun.pop(n).mean()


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
        self.start = np.full(shape, np.iinfo(np.int64).max)
        self.end = np.full(shape, _NAT)
        self.last = max(window.last for window in windows)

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
        start, end = (_of_pairs(patch, name) for name in ("starttime", "endtime"))
        at = [of[x] for of, x in zip(self.places, window.labels, strict=True)]
        pairs = np.ix_(*at)
        self.count[pairs] += np.where(good, count, 0)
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

    def mean(self) -> Patch:
        """The stack."""
        with np.errstate(invalid="ignore"):  # (NaN without a window)
            self.sum /= np.expand_dims(self.count, self.axis)
        coords = self.coords | {"n_windows": (self.pairs, self.count)}
        if self.last != _NAT:
            self.start[self.count == 0] = _NAT
            coords["last_starttime"] = (), np.datetime64(self.last, "ns")
            for name, times in (("starttime", self.start), ("endtime", self.end)):
                coords[name] = self.pairs, times.view("M8[ns]")
        return Patch(self.sum.astype(self.dtype), coords, self.dims, self.attrs)


def _coordinate(labels: list, like: Coord) -> list | Coord:
    """The coordinate of these labels, in the units of ``like``."""
    if like._raw.is_text:
        return labels
    made = np.array(labels)
    # (the units of times are their dtype's)
    return get_coord(made, units=None if made.dtype.kind in "mM" else like.units)
