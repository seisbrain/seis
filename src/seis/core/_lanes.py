"""
Waveforms as the bindings take them: the lanes of a patch or a spool.

A lane is one evenly sampled stretch of one channel, a row of a patch. The
components of a station, and stations whose records start at other samples,
are in different patches, so functions on waveforms gather lanes by station
across patches and never read patches themselves.
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Iterator
from contextlib import contextmanager
from functools import cached_property
from itertools import chain
from typing import Any, NamedTuple

import numpy as np

from seis._patch import Patch, Spool, get_coord, spool
from seis._seis import patch as _bindings
from seis._seis.patch import equal_rates as equal_rates
from seis.core._traces import split_traces
from seis.core.select import NSLC

#: The units of each motion of the ground, as patches state them.
MOTION = {"displacement": "m", "velocity": "m/s", "acceleration": "m/s^2"}

#: The samples that `Lanes.parts()` hands on at once (256 MB as float64), and
#: those up to which a patch is read whole.
PART = 32_000_000
#: A kernel runs a lane on each thread, so a part goes on to this many lanes
#: while it has at most `LARGE_PART` samples (1 GB as float64): channels of a
#: day at 200 Hz have 17 million each.
PART_LANES = 8
LARGE_PART = 128_000_000


def same_rate(rates: np.ndarray, rate: float | np.ndarray) -> np.ndarray:
    """Which of ``rates`` are ``rate``, to 1e-5 of it, a sample in 100,000.
    Digitizers that measure their rate state it record by record, up to 2e-6
    apart, and ObsPy rounds the sample spacing of SAC files. The one rule for
    what is one sampling rate; `equal_rates()` makes such rates equal."""
    return np.abs(rates - rate) <= _bindings.SAME_RATE * rate


class Piece(NamedTuple):
    """A stretch of a lane for `Lanes.pieces()`."""

    lane: int
    #: Its first sample, and how many.
    first: int
    count: int
    #: New samples for them, the new channel code, and the lane and sample
    #: whose times they have; None for the lane's own.
    samples: np.ndarray | None = None
    channel: str | None = None
    timed: tuple[int, int] | None = None


@contextmanager
def named(lanes: Lanes) -> Generator[None]:
    """A kernel's errors name one of ``lanes`` by its number: those raised
    here by its codes, or the row of the patch if it has none."""
    try:
        yield
    except ValueError as e:
        of = re.match(r"trace (\d+)(?=: )", str(e))
        if not of:
            raise
        k = int(of[1])
        name = f"trace {lanes.ids[k]}"
        if not lanes.ids[k].strip("."):
            name = f"row {lanes.row[k]} of patch {lanes.patch[k]}"
        raise ValueError(f"{name}{str(e)[of.end() :]}") from None


class Lanes:
    """
    Lanes in the order of the spool, by position. Each column is a numpy
    array with one value per lane; text is ``str``.
    """

    #: The codes (``channel`` is the coordinate ``seed_channel``).
    network: np.ndarray
    station: np.ndarray
    location: np.ndarray
    channel: np.ndarray
    #: First and last sample (ns since 1970; the same without samples), and
    #: whether they are lags (ns after zero lag; `lanes()`).
    start: np.ndarray
    end: np.ndarray
    lag: np.ndarray
    #: Number of samples, and samples per second as the file states them: what
    #: a channel is told by, and what a filter or a window is made for.
    npts: np.ndarray
    rate: np.ndarray
    #: How fast the recorder's clock ran: the samples per second of the times,
    #: as a fraction of ``rate``; 1 for most. `step` and `since()` use it, to
    #: turn times into samples.
    speed: np.ndarray
    #: The patch of the spool, and the row of it.
    patch: np.ndarray
    row: np.ndarray

    def __init__(self, columns: dict, grids: Any, source: Any):
        vars(self).update(columns)
        self._columns = tuple(columns)
        #: The exact times of each patch, and what the lanes are of
        #: (`_Patches`).
        self._grids = grids
        self._source = source
        #: The samples read of each patch, and its row that is their first.
        self._blocks: dict[int, tuple[int, np.ndarray]] = {}

    def __len__(self) -> int:
        return len(self.start)

    def take(self, lanes) -> Lanes:
        """These lanes (positions or a mask), in this order."""
        columns = {name: getattr(self, name)[lanes] for name in self._columns}
        out = Lanes(columns, self._grids, self._source)
        out._blocks = self._blocks
        return out

    @property
    def place(self) -> np.ndarray:
        """The place of the patch of each lane in the waveforms given (a patch
        given twice is there once); of a part of a trace with gaps, that of
        the trace."""
        return self._source.places[self.patch]

    def used(self, chosen) -> tuple[Lanes, np.ndarray]:
        """The lanes that are ``chosen`` (positions, some more than once), each
        once, and the place of each choice among them."""
        once, at = np.unique(np.asarray(chosen, dtype=np.int64), return_inverse=True)
        return self.take(once), at

    # ------------------------------------------------------------ samples

    def samples(self, lane: int) -> np.ndarray:
        """The samples of a lane as they are stored, a read-only view."""
        p, row = int(self.patch[lane]), int(self.row[lane])
        if not self._holds(p, row, row + 1):
            self._block(p)
        first, block = self._blocks[p]
        return block[row - first]

    def _holds(self, p: int, first: int, last: int) -> bool:
        """Whether these rows of patch ``p`` have been read."""
        if p not in self._blocks:
            return False
        start, block = self._blocks[p]
        return start <= first and last <= start + len(block)

    def _block(self, p: int) -> tuple[int, np.ndarray]:
        """Samples of patch ``p``, a lane in each row, and its row that is
        the first of them: all its rows, or of a patch above `PART` those from
        the first to the last of the lanes here."""
        patch = self._source.spool[p]
        dim = _axes(patch)[1]
        first, last = 0, 1 if dim is None else patch.shape[patch.get_axis(dim)]
        where = {}
        if dim is not None and patch.size > PART:
            rows = self.row[self.patch == p]
            first, last = int(rows.min()), int(rows.max()) + 1
            where = {dim: (first, last)}
        if self._holds(p, first, last):
            return self._blocks[p]
        self._blocks.pop(p, None)  # (before more is read)
        self._blocks[p] = first, _rows(patch, where)
        return self._blocks[p]

    def read(self, lane, first, count) -> list[np.ndarray]:
        """``count[i]`` samples from sample ``first[i]`` on of lane
        ``lane[i]``, as they are stored. Of a file only those are read, and
        nothing is kept."""
        lane = np.asarray(lane, dtype=np.int64)
        of_patch: dict[tuple[int, int, int], list[int]] = {}
        wanted = zip(self.patch[lane].tolist(), first, count, strict=True)
        for i, (p, begin, n) in enumerate(wanted):
            of_patch.setdefault((p, int(begin), int(n)), []).append(i)
        out: list = [None] * len(lane)
        for (p, begin, n), places in of_patch.items():
            patch = self._source.spool[p]
            time, dim = _axes(patch)
            rows = self.row[lane[places]]
            order = np.argsort(rows)
            # (rows next to each other at once)
            ends = np.flatnonzero(np.diff(rows[order]) != 1) + 1
            for run in np.split(order, ends):
                where = {time: (begin, begin + n)}
                if dim is not None:
                    where[dim] = int(rows[run[0]]), int(rows[run[-1]]) + 1
                for i, samples in zip(run, _rows(patch, where), strict=True):
                    out[places[i]] = samples
        return out

    @property
    def dtype(self) -> np.ndarray:
        """The number of numpy's type that the samples of each lane have."""
        patches, of = np.unique(self.patch, return_inverse=True)
        numbers = [self._source.spool[p].dtype.num for p in patches.tolist()]
        return np.array(numbers, dtype=np.int64)[of]

    @property
    def data(self) -> np.ndarray | list[np.ndarray]:
        """
        The samples as the bindings take them, C-contiguous float64: one
        array with a lane in each row where the lanes are a whole patch,
        else an array per lane. Views where the patch holds them so, else
        one copy.
        """
        if len(self) and (self.patch == self.patch[0]).all():
            first, block = self._block(int(self.patch[0]))
            if np.array_equal(self.row - first, np.arange(len(block))):
                return np.ascontiguousarray(block, dtype=np.float64)
        rows = map(self.samples, range(len(self)))
        return [np.ascontiguousarray(row, dtype=np.float64) for row in rows]

    def parts(self) -> Iterator[tuple[int, Lanes]]:
        """The lanes in order, in parts of at most `PART` samples, or of
        `PART_LANES` lanes and `LARGE_PART` samples (a longer lane is a part),
        and the position of the first lane of each. What was read for a part
        is let go after it, unless the next one needs it."""
        ends = np.cumsum(self.npts)
        first = 0
        while True:
            most = np.array([PART, LARGE_PART]) + (ends[first - 1] if first else 0)
            small, large = np.searchsorted(ends, most, "right").tolist()
            last = max(first + 1, small, min(first + PART_LANES, large))
            yield first, self.take(slice(first, last))
            next_patch = self.patch[last] if last < len(self) else None
            for p in set(self.patch[first:last].tolist()) - {next_patch}:
                self._blocks.pop(p, None)
            if last >= len(self):
                return
            first = last

    def in_parts(self, kernel: Callable[..., dict]) -> dict[str, np.ndarray]:
        """The columns of ``kernel(data, rates)`` of the `parts()`, joined:
        with a row for each lane, or with the lane of each row in
        ``trace``."""
        found = []
        for first, part in self.parts():
            with named(part):
                columns = dict(kernel(part.data, part.rate))
            if "trace" in columns:
                columns["trace"] = columns["trace"] + first
            found.append(columns)
        return {k: np.concatenate([c[k] for c in found]) for k in found[0]}

    def at_picks(self, kernel: Callable[..., dict], lane) -> dict[str, np.ndarray]:
        """The columns of ``kernel(data, rates, lanes, picks)`` of the
        `parts()`, a row for each pick in the order of ``lane``, the lanes of
        the picks: ``picks`` are the positions of those on a part, ``lanes``
        theirs in it."""
        lane = np.asarray(lane, dtype=np.int64)
        # (by lane: of several errors, that of the first lane is raised)
        order = np.argsort(lane, kind="stable")
        found = []
        for first, part in self.parts():
            a, b = np.searchsorted(lane[order], [first, first + len(part)])
            if a == b and (len(lane) or found):
                continue
            here = order[a:b]
            with named(part):
                found.append(kernel(part.data, part.rate, lane[here] - first, here))
        back = np.argsort(order)
        return {k: np.concatenate([c[k] for c in found])[back] for k in found[0]}

    @property
    def of_traces(self) -> bool:
        """Whether the waveforms are ObsPy's traces."""
        return isinstance(self._source, _Traces)

    def like(self, arrays, **attrs):
        """
        New samples in the kind of input: a patch for a patch, else a spool
        (ObsPy's traces, until seis has none, for traces).

        Parameters
        ----------
        arrays : numpy.ndarray or sequence of numpy.ndarray
            The samples of each lane, as many as it has. The lanes are in
            the order of the spool, each once; what `take()` left out is not
            in the result, nor is a patch of a spool without a lane.
        **attrs
            What to change in the attrs of each patch, such as
            ``data_units`` (None: without it).
        """
        places = list(zip(self.patch.tolist(), self.row.tolist(), strict=True))
        assert places == sorted(set(places)), "lanes in the order of the spool"
        return self._source.like(self, arrays, attrs)

    def waveforms(self):
        """The lanes as waveforms, in the kind of input (`like()`): without
        what `take()` left out, and traces split at gaps."""
        return self.like([self.samples(k) for k in range(len(self))])

    def pieces(self, pieces: Iterable[Piece]):
        """Stretches of the lanes in the kind of input (`like()`): for each
        patch one with those of its lanes that have the same times."""
        groups: dict[tuple, list[Piece]] = {}
        for piece in sorted(pieces, key=lambda x: (x.lane, x.first)):
            at = piece.timed or (piece.lane, piece.first)
            time = int(self.times([at[1]], [at[0]])[0].astype(np.int64))
            place = int(self.patch[piece.lane]), piece.first, piece.count
            key = (*place, time, float(self.step[at[0]]))
            groups.setdefault(key, []).append(piece)
        return self._source.pieces(self, [groups[key] for key in sorted(groups)])

    def cut(self, lane: int, first: int, count: int) -> Patch:
        """``count`` samples of a lane from sample ``first`` on, copied, as a
        patch of one channel: its labels are those of the lane along the
        dimension of the channels (``channel`` in a patch of time alone)."""
        patch, row = self._source.spool[int(self.patch[lane])], int(self.row[lane])
        (dim,) = [d for d in patch.dims if d != "time"] or ["channel"]
        where = {dim: (row, row + 1)} if dim in patch.dims else {}
        part = patch.select(time=(first, first + count), **where, samples=True)
        coords = {n: (part.coords.dim_map[n], c) for n, c in part.coords.items()}
        dims = part.dims
        if dim not in dims:
            dims = (dim, "time")
            if dim in coords:  # (the code of the one channel)
                coords[dim] = ((dim,), np.atleast_1d(coords[dim][1].values).tolist())
        samples = self.samples(lane)[first : first + count].copy()
        data = np.expand_dims(samples, dims.index(dim))
        return Patch(data, coords, dims, dict(part.attrs))

    # -------------------------------------------------------------- times

    @property
    def step(self) -> np.ndarray:
        """The time from a sample of each lane to the next (ns)."""
        return 1e9 / (self.rate * self.speed)

    def since(self, time: int, lane: int) -> float:
        """The time (s) from the first sample of a lane to ``time`` (ns) as
        the recorder counted it: the samples between, over ``rate``."""
        return (time - int(self.start[lane])) / 1e9 * float(self.speed[lane])

    def apart(self, lanes, within: float) -> float:
        """How far, in intervals, the samples of lanes may be apart and still
        be of one time: ``within``, and up to half an interval what the clock
        went from its rate in one of them. The reader spreads that evenly over
        the lane, so the times of lanes that begin or end elsewhere differ by
        as much, though one clock timed them."""
        went = self.npts[lanes] * np.abs(self.speed[lanes] - 1.0)
        return max(within, min(within + float(went.max()), 0.5))

    def times(self, index, lanes=slice(None)) -> np.ndarray:
        """The times (``datetime64[ns]``) of sample ``index[i]`` of lane
        ``lanes[i]`` (of each lane, without), as the patch labels them; NaT
        for an index below 0."""
        index = np.asarray(index, dtype=np.int64)
        return self._grids.times(self.patch[lanes], index).view("datetime64[ns]")

    # -------------------------------------------------------------- codes

    def codes(self, lanes=slice(None)) -> dict[str, np.ndarray]:
        """The code columns of a result table, a row for each of ``lanes``."""
        return {name: getattr(self, name)[lanes] for name in NSLC}

    @cached_property
    def ids(self) -> list[str]:
        """NET.STA.LOC.CHA of each lane."""
        return list(map(".".join, zip(*self.codes().values(), strict=True)))

    def coordinate(self, name: str) -> list:
        """The value of a coordinate for each lane: that of its channel, or
        the one along no dimension; None for the lanes of a patch without
        either."""
        values: dict[int, np.ndarray] = {}
        out = []
        for p, row in zip(self.patch.tolist(), self.row.tolist(), strict=True):
            if p not in values:
                patch = self._source.spool[p]
                on = patch.coords.dim_map.get(name, ("time",))
                found = [] if "time" in on else patch.coords[name].values
                found = np.atleast_1d(np.asarray(found))
                if not on:  # (several along no dimension are of no channel)
                    lanes = patch.size // max(len(patch.get_coord("time")), 1)
                    found = np.repeat(found, lanes if len(found) == 1 else 0)
                values[p] = found
            out.append(values[p][row] if len(values[p]) else None)
        return out

    def check_codes(self, lanes) -> None:
        """``ValueError`` if one of ``lanes`` has the codes of another lane of
        its patch: a pick, or a row of a result, could be of either."""
        rows = Counter(zip(self.patch.tolist(), self.ids, strict=True))
        for k in lanes:
            if rows[self.patch[k], self.ids[k]] > 1:
                raise ValueError(
                    f"stream: several channels of a patch have the codes "
                    f"{self.ids[k]}, which do not say which of them is meant; "
                    "give them different codes, or select one"
                )

    def units(self, lanes) -> list[str]:
        """The units (``data_units``) that the patch of each of ``lanes``
        states, "" without."""
        patches = (self._source.spool[p] for p in self.patch[lanes].tolist())
        return [str(patch.attrs.get("data_units") or "") for patch in patches]

    def check_units(self, lanes, units: tuple[str, ...], advice: str) -> None:
        """``ValueError`` if the patch of one of ``lanes`` states units of its
        samples (``data_units``) that are none of ``units``; ``advice`` says
        what to do. A patch that states none passes."""
        for p, k in dict(zip(self.patch[lanes].tolist(), lanes, strict=True)).items():
            stated = self._source.spool[p].attrs.get("data_units")
            if stated and not any(_bindings.same_units(str(stated), u) for u in units):
                raise ValueError(
                    f"stream: {self.ids[k]} is in {stated}, not in "
                    f"{' or '.join(units)}: {advice}, or correct the units with "
                    "patch.update_attrs(data_units=...)"
                )

    @cached_property
    def by_channel(self) -> list[list[int]]:
        """The lanes of each channel: those of the same codes. Rows of one
        patch are different channels, even of the same codes; a lane without
        codes is a channel by itself."""
        seen: Counter[tuple[int, str]] = Counter()
        out: dict[tuple[str, int], list[int]] = {}
        for k, (p, code) in enumerate(zip(self.patch.tolist(), self.ids, strict=True)):
            row = seen[p, code]  # among those of its codes in the patch
            seen[p, code] += 1
            key = (code, row) if code != "..." else ("", k)
            out.setdefault(key, []).append(k)
        return list(out.values())

    @cached_property
    def by_station(self) -> dict[tuple[str, str], list[int]]:
        """The lanes of each (network, station), in order."""
        out: dict[tuple[str, str], list[int]] = {}
        for k, key in enumerate(zip(self.network, self.station, strict=True)):
            out.setdefault(key, []).append(k)
        return out

    @cached_property
    def by_instrument(self) -> dict[tuple[str, str, str, str], dict[str, list[int]]]:
        """The lanes of each instrument (network, station, location, and the
        channel code without its last letter) by that letter, the component
        (upper case)."""
        out: dict[tuple[str, str, str, str], dict[str, list[int]]] = {}
        for k, (*site, channel) in enumerate(zip(*self.codes().values(), strict=True)):
            components = out.setdefault((*site, channel[:-1]), {})
            components.setdefault(channel[-1:].upper(), []).append(k)
        return out

    # ----------------------------------------------------- choice of lanes

    def on_channel(
        self, pick: tuple, letter: str, exact_location: bool = False
    ) -> list[int]:
        """The lanes of the station of ``pick`` (network, station, location,
        channel, time in ns), its location and band and instrument codes
        where the pick has them, and component ``letter``, at any time.
        With ``exact_location`` an empty location matches only an empty
        one."""
        net, sta, loc, cha, _ = pick
        out = []
        for k in self.by_station.get((net, sta), ()):
            channel = self.channel[k]
            if ((loc or exact_location) and self.location[k] != loc) or (
                len(cha) >= 2 and channel[:2] != cha[:2]
            ):
                continue
            if channel[-1:].upper() == letter:
                out.append(k)
        return out

    def find(
        self, pick: tuple, letter: str, exact_location: bool = False
    ) -> tuple[int, float]:
        """The lane of `on_channel()` that holds the pick's time farthest
        from its ends (of overlapping ones the likeliest to hold the
        windows; the first of equals); and the pick's sample position in
        it. (-1, NaN) if none."""
        time = pick[-1]
        best, margin = (-1, np.nan), -1.0
        for k in self.on_channel(pick, letter, exact_location):
            rate = self.rate[k]
            index = (time - self.start[k]) * rate / 1e9 * self.speed[k]
            if time <= self.end[k]:
                # (the time of the last sample can be rounded up)
                index = min(index, self.npts[k] - 1.0)
            room = min(index, self.npts[k] - 1 - index) / rate
            if room >= 0.0 and room > margin:
                best, margin = (k, index), room
        return best

    def covering(
        self, lanes, time: int, window: tuple[int, int]
    ) -> tuple[list[int], list[str]]:
        """The lane of each channel among ``lanes`` that contains ``time``
        and the most of ``window`` (its start and end; all in ns), the first
        of equals; and the ids of the channels without one."""
        chosen: dict[str, tuple[float, int]] = {}
        for k in lanes:
            most, _ = chosen.setdefault(self.ids[k], (-np.inf, -1))
            if self.npts[k] and self.start[k] <= time <= self.end[k]:
                held = min(self.end[k], window[1]) - max(self.start[k], window[0])
                if held > most:
                    chosen[self.ids[k]] = (held, k)
        without = [code for code, (_, k) in chosen.items() if k < 0]
        return [k for _, k in chosen.values() if k >= 0], without

    def common(self, lanes, within: float = 0.01) -> tuple[list[int], int] | None:
        """
        The common time span of lanes: the first sample of each in it, and
        the number of samples, each with the nearest one of the first lane.
        None without one: other sampling rates (`same_rate()`), no common
        sample, or samples farther from those of the first lane than
        `apart()` allows.
        """
        rate = self.rate[lanes]
        if not same_rate(rate, rate[0]).all():
            return None
        step = self.step[lanes]
        since = self.start[lanes] - self.start[lanes][0]
        # (halves up, so that the parts of a record pair as the whole does)
        at = np.floor(since / step[0] + 0.5).astype(np.int64)
        first = at.max() - at
        count = int((self.npts[lanes] - first).min())
        if count < 1:
            return None
        # (rates that differ slightly drift apart; times are whole ns)
        off = since + first * step - first[0] * step[0]
        drift = (count - 1) * (step - step[0])
        most = self.apart(lanes, within) * step[0]
        if np.abs([off, off + drift]).max() > most + 1.0:
            return None
        return first.tolist(), count


def _axes(patch: Patch) -> tuple[str, str | None]:
    """The dimension of ``patch`` along its samples, and that of its lanes, if
    it has more than one."""
    time = "time" if "time" in patch.dims else "lag_time"
    # (one label, as that of the source of correlations, is one row)
    sizes = zip(patch.dims, patch.shape, strict=True)
    return time, next((d for d, n in sizes if d != time and n != 1), None)


def _rows(patch: Patch, where: dict[str, tuple[int, int]]) -> np.ndarray:
    """The samples of ``patch`` ``where`` (first and last position along some
    dimensions) it says, a lane in each row."""
    if where:  # (a dimension may have the name of an argument of `select()`)
        patch = Patch._of(patch._raw.select(where, True))
    data = np.moveaxis(patch.data, patch.get_axis(_axes(patch)[0]), -1)
    return data.reshape(math.prod(data.shape[:-1]), data.shape[-1])


class _Patches:
    """A spool the lanes are of, and whether it was given as one patch."""

    def __init__(self, given):
        self.lone = isinstance(given, Patch)
        self.spool = spool(given)
        #: The place of each patch in what was given.
        self.places = np.arange(len(self.spool))

    def like(self, lanes: Lanes, arrays, attrs: dict):
        kept = [0] if self.lone else np.unique(lanes.patch).tolist()
        first, last = (np.searchsorted(lanes.patch, kept, s) for s in ("left", "right"))
        patches = [
            _like(self.spool[p], lanes.row[a:b], arrays[a:b], attrs)
            for p, a, b in zip(kept, first, last, strict=True)
        ]
        return patches[0] if self.lone else Spool(patches)

    def pieces(self, lanes: Lanes, groups: list[list[Piece]]):
        out = [self._piece(lanes, group) for group in groups]
        if not self.lone:
            return Spool(out)
        # (the lanes of one patch have its times, so there is one)
        return out[0] if out else _like(self.spool[0], np.arange(0), [], {})

    def _piece(self, lanes: Lanes, pieces: list[Piece]) -> Patch:
        """These stretches, of the same times, of one patch."""
        of, rows = [x.lane for x in pieces], lanes.row[[x.lane for x in pieces]]
        first, count = pieces[0].first, pieces[0].count
        patch = whole = self.spool[int(lanes.patch[of[0]])]
        if count < lanes.npts[of[0]]:
            patch = patch.select(time=(first, first + count), samples=True)
        if all(x.samples is None for x in pieces) and (np.diff(rows) == 1).all():
            if len(rows) < _lane_count(whole):  # (the name may be that of an argument)
                dim = next(d for d in patch.dims if d != "time")
                span = int(rows[0]), int(rows[-1]) + 1
                patch = Patch._of(patch._raw.select({dim: span}, True))
            return patch
        arrays = [
            lanes.samples(x.lane)[first : first + count]
            if x.samples is None
            else x.samples
            for x in pieces
        ]
        out = _like(patch, rows, arrays, {})
        codes = lanes.codes(of)
        codes["channel"] = np.array(
            [x.channel or lanes.channel[x.lane] for x in pieces], dtype=object
        )
        coords = {n: (out.coords.dim_map[n], c) for n, c in out.coords.items()}
        if timed := pieces[0].timed:
            lane, at = timed
            other = self.spool[int(lanes.patch[lane])]
            other = other.select(time=(at, at + count), samples=True)
            coords["time"] = ("time",), other.get_coord("time")
        attrs = _recoded(coords, dict(out.attrs), codes)
        return Patch(out.data, coords, out.dims, attrs)


def _lane_count(patch: Patch) -> int:
    """The number of lanes of a patch."""
    return patch.size // max(patch.shape[patch.get_axis("time")], 1)


def _recoded(coords: dict, attrs: dict, codes: dict[str, np.ndarray]) -> dict:
    """``attrs`` with these channel codes of the lanes of a patch, or
    ``coords``, changed, where the codes are coordinates."""
    channels = codes["channel"].tolist()
    names = [name for name in ("seed_channel", "channel") if name in coords]
    name = next((n for n in names if n[0] == "s" or coords[n][1]._raw.is_text), None)
    if name is None:  # (one code for the patch)
        attrs = attrs | {
            "seed_channel" if "seed_channel" in attrs else "channel": channels[0]
        }
    else:
        on = coords[name][0]
        coords[name] = on, channels if on else channels[0]
    ids = _bindings.source_ids(list(zip(*codes.values(), strict=True)))
    if "source_id" in coords:
        on = coords.pop("source_id")[0]
        if ids:
            coords["source_id"] = on, ids if on else ids[0]
    if attrs.pop("source_id", None) and ids:
        attrs["source_id"] = ids[0]
    return attrs


def _like(patch: Patch, rows: np.ndarray, arrays, attrs: dict) -> Patch:
    """``patch`` with other samples in these of its rows, the rest left out."""
    (dim,) = [d for d in patch.dims if d != "time"] or [None]
    if not len(rows) and not patch.shape[patch.get_axis("time")]:
        # (without samples a patch may have no lanes; none was left out)
        rows = np.arange(1 if dim is None else patch.shape[patch.get_axis(dim)])
        arrays = np.zeros((len(rows), 0))
    elif dim is None and not len(rows):  # (its one lane left out: no samples)
        return _like(patch.select(time=(0, 0), samples=True), rows, arrays, attrs)
    whole = dim is None or len(rows) == patch.shape[patch.get_axis(dim)]
    coords = {}
    for name, coord in patch.coords.items():
        on = patch.coords.dim_map[name]
        if whole or dim not in on:
            coords[name] = (on, coord)
        elif coord._raw.is_text:
            coords[name] = (on, coord.values.take(rows))
        elif coord._raw.is_blank:
            shape = [
                len(rows) if d == dim else n
                for d, n in zip(on, coord.shape, strict=True)
            ]
            coords[name] = (on, get_coord(shape=tuple(shape), units=coord.units))
        else:
            labels = coord.values.take(rows, on.index(dim))
            # (the units of times are their dtype's)
            units = None if labels.dtype.kind in "mM" else coord.units
            coords[name] = (on, get_coord(labels, units=units))
    # (one lane, and the rows of one array, are not copied)
    data = arrays[0][np.newaxis] if len(rows) == 1 else np.asarray(arrays)
    data = data.reshape(len(rows), patch.shape[patch.get_axis("time")])
    data = data[0] if dim is None else data if patch.dims[-1] == "time" else data.T
    # (`data_id` names the samples there were)
    attrs = {"data_id": None, **attrs}
    kept = {name: v for name, v in patch.attrs.items() if name not in attrs}
    given = {name: v for name, v in attrs.items() if v is not None}
    return Patch(data, coords, patch.dims, kept | given)


class _Traces(_Patches):
    """ObsPy traces without gaps, until seis has none: each a patch. With
    ``components`` only the traces of those."""

    def __init__(self, given, components: Collection[str] | None):
        import obspy

        self.lone = isinstance(given, obspy.Trace)
        # (the text records of a log channel are no waveforms)
        kept = [
            (place, tr)
            for place, whole in enumerate([given] if self.lone else given)
            for tr in split_traces(whole)
            if tr.data.dtype.kind not in "SU"
            and (components is None or tr.stats.channel[-1:].upper() in components)
        ]
        self.traces = [tr for _, tr in kept]
        self.spool = Spool(map(self._patch, self.traces))
        self.places = np.array([place for place, _ in kept], dtype=np.int64)

    @staticmethod
    def _patch(trace) -> Patch:
        try:
            if trace.data.dtype.kind == "c":
                raise ValueError(f"dtype {trace.data.dtype} is not supported")
            return Patch.from_obspy(trace)
        except ValueError as e:
            why = str(e).removeprefix("from_obspy: ")
            raise ValueError(f"stream: {trace.id} cannot be used: {why}") from None

    def like(self, lanes: Lanes, arrays, attrs: dict):
        from seis.waveform import Stream, Trace

        kept = (self.traces[p] for p in lanes.patch)
        out = [
            Trace(data=x, header=tr.stats.copy())
            for x, tr in zip(arrays, kept, strict=True)
        ]
        return out[0] if self.lone and len(out) == 1 else Stream(out)

    def pieces(self, lanes: Lanes, groups: list[list[Piece]]):
        from obspy import UTCDateTime

        from seis.waveform import Stream, Trace

        out = []
        for lane, first, count, samples, channel, timed in chain(*groups):
            of, at = timed or (lane, first)
            if samples is None:
                samples = lanes.samples(lane)[first : first + count]
            header = self.traces[lanes.patch[lane]].stats
            out.append(
                Trace(data=samples, header=header).replace_stats(
                    starttime=UTCDateTime(ns=int(lanes.times([at], [of])[0])),
                    sampling_rate=float(lanes.rate[of]),
                    channel=channel or header.channel,
                )
            )
        return out[0] if self.lone and len(out) == 1 else Stream(out)


def _are_traces(waveforms) -> bool:
    """Whether these are ObsPy's: a trace, a stream or a list of traces."""
    obspy = sys.modules.get("obspy")  # (without it there are none)
    if obspy is None or isinstance(waveforms, obspy.Trace | obspy.Stream):
        return obspy is not None
    return isinstance(waveforms, list | tuple) and all(
        isinstance(trace, obspy.Trace) for trace in waveforms
    )


def lanes(
    waveforms, components: Collection[str] | None = None, *, lags: bool = False
) -> Lanes:
    """
    The lanes of waveforms.

    Parameters
    ----------
    waveforms : Patch, Spool or anything `seis.spool()` reads
        Patches of ``time`` and at most one other dimension, their times
        evenly spaced. ObsPy's traces are split at gaps (masked samples).
        The samples of files are read when `Lanes.data` or
        `Lanes.samples()` is.
    components : collection of str, optional
        The components (last letters of channel codes, upper case) the caller
        takes. ObsPy's traces of others are left out before they become
        patches; patches have their lanes whatever their component.
    lags : bool, default False
        Take patches whose samples are at lags too: a ``time`` of numbers (s)
        or time differences or, in patches without it, the ``lag_time`` of
        `Patch.correlate()` with one source.
    """
    if isinstance(waveforms, Iterable) and not hasattr(waveforms, "__getitem__"):
        waveforms = list(waveforms)  # an iterator, a set or a dict's values
    traces = _are_traces(waveforms)
    source = _Traces(waveforms, components) if traces else _Patches(waveforms)
    columns = _bindings.read_lanes(source.spool._raw, lags)
    grids = columns.pop("grids")
    for name in NSLC:
        columns[name] = columns[name].to_numpy(zero_copy_only=False)
    return Lanes(columns, grids, source)
