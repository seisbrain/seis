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
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterable, Iterator
from contextlib import contextmanager
from functools import cached_property
from itertools import groupby
from typing import Any, NamedTuple

import numpy as np

from seis._patch import Patch, Spool, get_coord, spool
from seis._patch._convert import MOTION as MOTION
from seis._seis import patch as _bindings
from seis._seis.patch import equal_rates as equal_rates
from seis.core.select import NSLC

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

    #: The codes.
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

    def __init__(self, columns: dict, grids: Any, of: Spool | list[Patch], lone: bool):
        vars(self).update(columns)
        self._columns = tuple(columns)
        #: The exact times of each patch, the patches, and whether they were
        #: given as one patch.
        self._grids = grids
        self._spool = of
        self._lone = lone
        #: The samples read of each patch, and its row that is their first.
        self._blocks: dict[int, tuple[int, np.ndarray]] = {}
        #: Of the patches read last and those with blocks, the ones that a step
        #: had still to make; and which of them have no block.
        self._computed: dict[int, Patch] = {}
        self._loose: set[int] = set()
        #: The positions of the missing samples of the lanes looked at.
        self._missing: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.start)

    def take(self, lanes) -> Lanes:
        """These lanes (positions or a mask), in this order."""
        columns = {name: getattr(self, name)[lanes] for name in self._columns}
        out = Lanes(columns, self._grids, self._spool, self._lone)
        out._blocks, out._computed = self._blocks, self._computed
        out._loose = self._loose
        return out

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

    def _patch(self, p: int, keep: Collection[int] = ()) -> Patch:
        """Patch ``p`` of the spool, to read parts of. A step that waits makes
        a whole patch, and would again for each part: what it makes is held
        until that of another patch is made, or longer for the patches to
        ``keep`` and those with a block, which is a view."""
        patch = self._computed.get(p)
        if patch is None and (patch := self._spool[p])._raw.is_pending:
            for q in self._loose.difference(keep):
                self._loose.remove(q)
                self._computed.pop(q, None)
            patch = self._computed[p] = patch.load()
            self._loose.add(p)
        return patch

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
        patch = self._spool[p]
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
        self._loose.add(p)  # (until its block is there, which may fail)
        self._blocks[p] = first, _rows(self._patch(p), where)
        self._loose.discard(p)
        return self._blocks[p]

    def read(self, lane, first, count, again=True) -> list[np.ndarray]:
        """``count[i]`` samples from sample ``first[i]`` on of lane
        ``lane[i]``, as they are stored. Of a file only those are read, and
        nothing is kept but what a step made (`_patch()`): of a patch of which
        no lane is read ``again`` soon only until its samples are copied, as they
        may be a small part of it."""
        lane = np.asarray(lane, dtype=np.int64)
        again = self.patch[lane[np.broadcast_to(again, len(lane))]]
        done = {*self.patch[lane].tolist()}.difference(again.tolist())
        of_patch: dict[tuple[int, int, int], list[int]] = {}
        wanted = zip(self.patch[lane].tolist(), first, count, strict=True)
        for i, (p, begin, n) in enumerate(wanted):
            of_patch.setdefault((p, int(begin), int(n)), []).append(i)
        out: list = [None] * len(lane)
        keep, last = {p for p, _, _ in of_patch}, -1
        for (p, begin, n), places in sorted(of_patch.items()):
            if p != last and last in done:
                keep.remove(last)
            last, patch = p, self._patch(p, keep)
            time, dim = _axes(patch)
            apart = p in done and p in self._computed
            rows = self.row[lane[places]]
            order = np.argsort(rows)
            # (rows next to each other at once)
            ends = np.flatnonzero(np.diff(rows[order]) != 1) + 1
            for run in np.split(order, ends):
                where = {time: (begin, begin + n)}
                if dim is not None:
                    where[dim] = int(rows[run[0]]), int(rows[run[-1]]) + 1
                for i, samples in zip(run, _rows(patch, where), strict=True):
                    out[places[i]] = samples.copy() if apart else samples
        return out

    @property
    def dtype(self) -> np.ndarray:
        """The number of numpy's type that the samples of each lane have."""
        patches, of = np.unique(self.patch, return_inverse=True)
        numbers = [self._spool[p].dtype.num for p in patches.tolist()]
        return np.array(numbers, dtype=np.int64)[of]

    @property
    def data(self) -> np.ndarray | list[np.ndarray]:
        """
        The samples as the bindings take them, C-contiguous float64: one
        array with a lane in each row where the lanes are a whole patch,
        else an array per lane. Views where the patch holds them so, else
        one copy.
        """
        rows = map(self.samples, range(len(self)))
        if len(self) and (self.patch == self.patch[0]).all():
            first, block = self._block(int(self.patch[0]))
            if np.array_equal(self.row - first, np.arange(len(block))):
                return np.ascontiguousarray(block, dtype=np.float64)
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
                self._computed.pop(p, None)
                self._loose.discard(p)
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

    def like(self, arrays, **attrs) -> Patch | Spool:
        """
        New samples in the kind of input: a patch for a patch, else a spool.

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
        kept = [0] if self._lone else np.unique(self.patch).tolist()
        first, last = (np.searchsorted(self.patch, kept, s) for s in ("left", "right"))
        patches = [
            _like(self._spool[p], self.row[a:b], arrays[a:b], attrs)
            for p, a, b in zip(kept, first, last, strict=True)
        ]
        return patches[0] if self._lone else Spool(patches)

    def waveforms(self) -> Patch | Spool:
        """The lanes as waveforms, in the kind of input (`like()`): without
        what `take()` left out."""
        return self.like([self.samples(k) for k in range(len(self))])

    def pieces(self, pieces: Iterable[Piece]) -> Patch | Spool:
        """Stretches of the lanes in the kind of input (`like()`): for each
        patch one with those of its lanes that have the same times."""
        groups: dict[tuple, list[Piece]] = {}
        for piece in sorted(pieces, key=lambda x: (x.lane, x.first)):
            at = piece.timed or (piece.lane, piece.first)
            time = int(self.times([at[1]], [at[0]])[0].astype(np.int64))
            place = int(self.patch[piece.lane]), piece.first, piece.count
            key = (*place, time, float(self.step[at[0]]))
            groups.setdefault(key, []).append(piece)
        out = []
        for p, keys in groupby(sorted(groups), key=lambda key: key[0]):
            own = [groups[key] for key in keys]
            # (one that waits may go on waiting for a single patch made of it)
            uses = sum(any(x.samples is None for x in of) for of in own)
            shared = uses > 1 or p in self._computed
            patch = self._patch(p) if shared else self._spool[p]
            out += [self._piece(patch, of) for of in own]
        if not self._lone:
            return Spool(out)
        # (the lanes of one patch have its times, so there is one)
        return out[0] if out else _like(self._spool[0], np.arange(0), [], {})

    def _piece(self, whole: Patch, pieces: list[Piece]) -> Patch:
        """These stretches of one patch, of the same times."""
        of, rows = [x.lane for x in pieces], self.row[[x.lane for x in pieces]]
        first, count = pieces[0].first, pieces[0].count
        patch = whole
        if count < self.npts[of[0]]:
            patch = patch.select(time=(first, first + count), samples=True)
        new = [y for x in pieces for y in (x.samples, x.channel, x.timed)]
        if all(y is None for y in new) and (np.diff(rows) == 1).all():
            if len(rows) < _lane_count(whole):  # (the name may be that of an argument)
                dim = next(d for d in patch.dims if d != "time")
                span = int(rows[0]), int(rows[-1]) + 1
                patch = Patch._of(patch._raw.select({dim: span}, True))
            return patch
        arrays = [
            self.samples(x.lane)[first : first + count]
            if x.samples is None
            else x.samples
            for x in pieces
        ]
        out = _like(patch, rows, arrays, {})
        codes = self.codes(of)
        codes["channel"] = np.array(
            [x.channel or self.channel[x.lane] for x in pieces], dtype=object
        )
        coords = {n: (out.coords.dim_map[n], c) for n, c in out.coords.items()}
        if timed := pieces[0].timed:
            lane, at = timed
            other = self._spool[int(self.patch[lane])]
            other = other.select(time=(at, at + count), samples=True)
            coords["time"] = ("time",), other.get_coord("time")
        attrs = _recoded(coords, dict(out.attrs), codes)
        return Patch(out.data, coords, out.dims, attrs)

    def cut(self, lane: int, first: int, count: int) -> Patch:
        """``count`` samples of a lane from sample ``first`` on, copied, as a
        patch of one channel: its labels are those of the lane along the
        dimension of the channels. That of a patch of time alone is
        ``seed_id``, or ``channel`` where it has no codes."""
        patch, row = self._spool[int(self.patch[lane])], int(self.row[lane])
        codes = [getattr(self, name)[lane] for name in NSLC]
        (dim,) = [d for d in patch.dims if d != "time"] or [
            "seed_id" if any(codes) else "channel"
        ]
        where = {dim: (row, row + 1)} if dim in patch.dims else {}
        part = patch.select(time=(first, first + count), **where, samples=True)
        coords = {n: (part.coords.dim_map[n], c) for n, c in part.coords.items()}
        dims = part.dims
        if dim not in dims:
            dims = (dim, "time")
            if dim == "seed_id":
                coords[dim] = (dim,), _bindings.seed_ids([codes])
            elif dim in coords:  # (the number of the one channel)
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
        the only one, along no dimension or one of a single label; None for
        the lanes of a patch without either."""
        values: dict[int, np.ndarray] = {}
        out = []
        for p, row in zip(self.patch.tolist(), self.row.tolist(), strict=True):
            if p not in values:
                patch = self._spool[p]
                time, _ = _axes(patch)
                on = patch.coords.dim_map.get(name, (time,))
                found = [] if time in on else patch.coords[name].values
                found = np.atleast_1d(np.asarray(found))
                if len(found) == 1:
                    found = np.repeat(found, _lane_count(patch))
                elif not on:  # (several along no dimension are of no channel)
                    found = found[:0]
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
                    f"waveforms: several channels of a patch have the codes "
                    f"{self.ids[k]}, which do not say which of them is meant; "
                    "give them different codes, or select one"
                )

    def stated(self, lane: int, name: str):
        """The attr ``name`` of the patch of a lane, None without."""
        return self._spool[int(self.patch[lane])].attrs.get(name)

    def units(self, lanes) -> list[str]:
        """The units (``data_units``) that the patch of each of ``lanes``
        states, "" without."""
        patches = (self._spool[p] for p in self.patch[lanes].tolist())
        return [str(patch.attrs.get("data_units") or "") for patch in patches]

    def check_units(self, lanes, units: tuple[str, ...], advice: str) -> None:
        """``ValueError`` if the patch of one of ``lanes`` states units of its
        samples (``data_units``) that are none of ``units``; ``advice`` says
        what to do. A patch that states none passes."""
        for p, k in dict(zip(self.patch[lanes].tolist(), lanes, strict=True)).items():
            stated = self._spool[p].attrs.get("data_units")
            if stated and not any(_bindings.same_units(str(stated), u) for u in units):
                raise ValueError(
                    f"waveforms: {self.ids[k]} is in {stated}, not in "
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
        lanes = self.on_channel(pick, letter, exact_location)
        lane, index = self.holding(lanes, [pick[-1]])
        return int(lane[0]), float(index[0])

    def holding(
        self, lanes: Collection[int], times, window: tuple[float, float] = (0.0, 0.0)
    ) -> tuple[np.ndarray, np.ndarray]:
        """The one of ``lanes`` that holds each of ``times`` (ns), and the
        ``window`` around it (s before and after), farthest from its ends, the
        first of equals, and the sample position in it: -1 and NaN if none holds
        the time. One of several with missing samples in the window comes after
        the others."""
        times, of = (np.asarray(x, dtype=np.int64) for x in (times, lanes))
        lane, index = np.full(len(times), -1), np.full(len(times), np.nan)
        margin = np.full(len(times), -np.inf)
        order = np.argsort(times)
        # (an end can be rounded down)
        a = np.searchsorted(times[order], self.start[of])
        b = np.searchsorted(times[order], self.end[of] + 1, "right")
        # (missing samples are looked for only where there is a choice)
        steps = np.zeros(len(times) + 1, dtype=np.int64)
        if any(window):
            np.add.at(steps, a[b > a], 1)
            np.add.at(steps, b[b > a], -1)
        several = np.cumsum(steps)[:-1] > 1
        for i in np.flatnonzero(b > a).tolist():
            k, at = of[i], order[a[i] : b[i]]
            rate, last = self.rate[k], self.npts[k] - 1.0
            here = (times[at] - self.start[k]) * rate / 1e9 * self.speed[k]
            # (or up, beyond the last sample)
            here = np.where(times[at] <= self.end[k], np.minimum(here, last), here)
            before, after = here / rate, (last - here) / rate
            room = np.minimum(before - window[0], after - window[1])
            if (look := several[a[i] : b[i]]).any():
                around = here - window[0] * rate, here + window[1] * rate + 1.0
                begin, end = np.clip(np.floor(np.array(around) + 0.5), 0, last + 1)
                gone = self.finite(k, begin, end) < end - begin
                room = np.where(look & gone, room - 1e9, room)
            # (equal to the times' ns)
            more = room > margin[at] + 1e-9
            better = (before >= 0.0) & (after >= 0.0) & more
            best = at[better]
            lane[best], index[best], margin[best] = k, here[better], room[better]
        return lane, index

    @cached_property
    def order(self) -> np.ndarray:
        """The place of each lane where nothing else tells lanes apart, whatever
        their order in the input: first the highest rate, then by the codes,
        then the one that begins first, then the one that ends last."""
        keys = -self.end, self.start, np.array(self.ids), -equal_rates(self.rate)
        out = np.empty(len(self), dtype=np.int64)
        out[np.lexsort(keys)] = np.arange(len(self))
        return out

    def best(self, lanes: list[int], key: Callable[[int], tuple]) -> int:
        """The first of ``lanes`` by ``key(lane)``, which puts those that cannot
        be used last, then by `order`. (One alone is not looked at.)"""
        if len(lanes) == 1:
            return lanes[0]
        return min(lanes, key=lambda k: (key(k), self.order[k]))

    def holds(self, lane: int, time: int) -> bool:
        """Whether ``time`` (ns) is within a lane."""
        return bool(self.npts[lane] and self.start[lane] <= time <= self.end[lane])

    def held(self, lane: int, window: tuple[int, int]) -> int:
        """How much of ``window`` (its start and end, ns) is within a lane (ns);
        negative for one apart from it."""
        return int(min(self.end[lane], window[1]) - max(self.start[lane], window[0]))

    def missing(self, lane: int) -> np.ndarray:
        """The positions of the samples of a lane that are missing (NaN, or
        infinite). They are kept, not the samples read for them."""
        if lane not in self._missing:
            (samples,) = self.read([lane], [0], [self.npts[lane]])
            self._missing[lane] = np.flatnonzero(~np.isfinite(samples))
        return self._missing[lane]

    def finite(self, lane, first, last) -> np.ndarray:
        """How many samples, none of them missing, lane ``lane[i]`` has from
        position ``first[i]`` up to ``last[i]``, which may be beyond its ends."""
        lane, first, last = np.broadcast_arrays(lane, first, last)
        first = np.clip(first, 0, self.npts[lane])
        last = np.clip(last, first, self.npts[lane])
        count = np.array(last - first, dtype=np.int64)
        for k in np.unique(lane).tolist():
            if len(gone := self.missing(k)):
                at = lane == k
                count[at] -= np.searchsorted(gone, last[at])
                count[at] += np.searchsorted(gone, first[at])
        return count

    def covering(
        self,
        lanes,
        time: int,
        window: tuple[int, int],
        key: Callable[[int], tuple] | None = None,
    ) -> tuple[list[int], list[str]]:
        """The lane of each channel among ``lanes`` that contains ``time``, of
        several the `best()` by ``key``: by default one without missing samples
        in ``window`` (its start and end; all in ns), then the one that holds the
        most of it. And the ids of the channels without one."""

        def most(k: int) -> tuple:
            a, b = (math.ceil(self.since(t, k) * self.rate[k]) for t in window)
            a, b = max(a, 0), min(b, int(self.npts[k]))
            return bool(self.finite(k, a, b) < b - a), -self.held(k, window)

        of: dict[str, list[int]] = {}
        for k in lanes:
            of.setdefault(self.ids[k], []).extend([k] if self.holds(k, time) else [])
        without = [code for code, ks in of.items() if not ks]
        return [self.best(ks, key or most) for ks in of.values() if ks], without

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


def _lane_count(patch: Patch) -> int:
    """The number of lanes of a patch."""
    return patch.size // max(patch.shape[patch.get_axis(_axes(patch)[0])], 1)


def _recoded(coords: dict, attrs: dict, codes: dict[str, np.ndarray]) -> dict:
    """``attrs`` with these channel codes of the lanes of a patch, and the ids
    made of them, or ``coords``, changed, where they are coordinates."""
    channels = codes["channel"].tolist()
    if "channel" in coords and coords["channel"][1]._raw.is_text:
        on = coords["channel"][0]
        coords["channel"] = on, channels if on else channels[0]
    elif "seed_id" not in coords or any(
        attrs.get(n)
        or (n in coords and n != "channel" and any(np.asarray(coords[n][1]).tolist()))
        for n in NSLC
    ):  # (one code for the patch; beside ids alone it would hide the others)
        attrs = attrs | {"channel": channels[0]}
    rows = list(zip(*codes.values(), strict=True))
    made = {
        "seed_id": _bindings.seed_ids(rows),
        "source_id": _bindings.source_ids(rows),
    }
    for name, ids in made.items():
        if name in coords:
            on = coords.pop(name)[0]
            if ids:
                coords[name] = on, ids if on else ids[0]
        if attrs.pop(name, None) and ids:
            attrs[name] = ids[0]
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


def lanes(waveforms, *, lags: bool = False) -> Lanes:
    """
    The lanes of waveforms.

    Parameters
    ----------
    waveforms : Patch, Spool or anything `seis.spool()` reads
        Patches of ``time`` and at most one other dimension, their times
        evenly spaced. The samples of files are read when `Lanes.data` or
        `Lanes.samples()` is.
    lags : bool, default False
        Take patches whose samples are at lags too: a ``time`` of numbers (s)
        or time differences or, in patches without it, the ``lag_time`` of
        `Patch.correlate()` with one source.
    """
    of = spool(waveforms)
    columns = _bindings.read_lanes(of._raw, lags)
    grids = columns.pop("grids")
    for name in NSLC:
        columns[name] = columns[name].to_numpy(zero_copy_only=False)
    # (a patch keeps what its steps make for its next use, but not what is read
    # of its file; that of the spool keeps either for itself)
    lone = isinstance(waveforms, Patch)
    waits = lone and waveforms._raw.is_pending
    return Lanes(columns, grids, [waveforms] if waits else of, lone)
