"""The groups of events that have a stress each, and which are neighbours."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype

from seis._seis import satsi as _satsi
from seis.core import geo
from seis.core._checks import positive
from seis.core._warn import skip_events
from seis.core.select import usable_origins
from seis.core.times import to_datetime64


@dataclass(frozen=True)
class Groups:
    """
    The group of each event, by its row in ``table`` (-1 for none). ``table``
    names the group of each row in its column ``group``; ``neighbors`` is a
    pair of rows in each row.
    """

    row: np.ndarray
    table: pd.DataFrame
    neighbors: np.ndarray


def _pairs(pairs) -> np.ndarray:
    """Pairs of rows as the binding takes them."""
    return np.ascontiguousarray(pairs, dtype=np.int64).reshape(-1, 2)


def _leave_out(events: np.ndarray, known: np.ndarray, what: str) -> None:
    """Warn of the events without ``what``; error if no event has it."""
    if not known.any():
        raise ValueError(f"no event with a focal mechanism has {what}")
    skip_events(f"without {what}", events[~known])


def labels(
    events: np.ndarray, groups, neighbors: Iterable[tuple[Hashable, Hashable]] | None
) -> Groups:
    """
    The ``groups`` (a Series or dict of labels by event id) of the event ids
    ``events``, in the order in which they come, then those that only
    ``neighbors`` names. Events without a label are left out with a warning.
    """
    groups = pd.Series(groups, dtype=object)
    groups.index = groups.index.astype("str")  # as the event tables have them
    if not groups.index.is_unique:
        raise ValueError("groups: the index has an event_id more than once")
    given = groups.reindex(events)
    known = given.notna().to_numpy()
    _leave_out(events, known, "a label in groups (its index is the event_id)")
    rows: dict[Hashable, int] = {}
    row = np.full(len(events), -1, dtype=np.int64)
    row[known] = [rows.setdefault(label, len(rows)) for label in given[known]]
    n_used = len(rows)
    pairs = [
        [rows.setdefault(label, len(rows)) for label in pair]
        for pair in (() if neighbors is None else neighbors)
    ]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError("neighbors: must be pairs of labels")
    if pairs and min(map(min, pairs)) >= n_used:
        raise ValueError("neighbors: no label is one of those in groups")
    names = list(rows)
    others = defaultdict(set)
    for a, b in pairs:
        others[a] |= {b} - {a}
        others[b] |= {a} - {b}
    for i, name in enumerate(names[n_used:], n_used):
        if len(others[i]) < 2 and not (groups == name).any():
            raise ValueError(
                f"neighbors: {name!r} is no label in groups, and has no second "
                "neighbour that it could connect"
            )
    # pandas would make floats of integers beside floats
    dtype = object if infer_dtype(names) == "mixed-integer-float" else None
    table = pd.DataFrame({"group": pd.Series(names, dtype=dtype)})
    return Groups(row, table, _pairs(pairs))


@dataclass(frozen=True)
class _Direction:
    """The cells along one direction: the one of each event, and columns that
    describe them."""

    cell: np.ndarray
    columns: dict[str, np.ndarray]


def _limited(n_cells: float) -> int:
    """The number of cells, or an error if they are too many."""
    limit = _satsi.LIMITS["max_groups"]
    if n_cells > limit:
        raise ValueError(f"the grid has {n_cells:.0f} cells, at most {limit} can be")
    return int(n_cells)


def _eastward(longitude: np.ndarray) -> tuple[float, np.ndarray]:
    """The longitude after the largest gap between the ``longitude`` (degrees),
    and how far east of it each one is: events across 180 degrees are not torn
    apart."""
    around = longitude % 360
    known = np.unique(around)
    west = np.roll(known, -1)[np.argmax(np.diff(known, append=known[0] + 360))]
    return west, (around - west) % 360


def _squares(degrees: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """The cells of ``spacing`` (degrees) with the ``degrees`` in their middle:
    the one of each value, and their centres."""
    middle = (degrees.min() + degrees.max()) / 2
    n = _limited(max(1.0, np.ceil(np.ptp(degrees) / spacing)))
    cell = np.floor((degrees - middle) / spacing + n / 2).astype(np.int64)
    return cell.clip(0, n - 1), middle + (np.arange(n) - (n - 1) / 2) * spacing


def _layers(what: str, names, breaks: np.ndarray, values, ends) -> _Direction:
    """The cells between ``breaks``, the outer ones open: up to ``ends``. The
    columns ``names`` are their lower and upper bounds."""
    increasing = breaks.ndim == 1 and (breaks[1:] > breaks[:-1]).all()
    if not (increasing and np.isfinite(breaks).all()):
        raise ValueError(f"{what}: must be increasing")
    low, high = (np.array([end], dtype=breaks.dtype) for end in ends)
    bounds = np.concatenate([low, breaks]), np.concatenate([breaks, high])
    cell = np.searchsorted(breaks, values, "right")
    return _Direction(cell, dict(zip(names, bounds, strict=True)))


def cells(
    events: np.ndarray,
    tables,
    horizontal_spacing,
    depth_breaks,
    time_breaks,
) -> Groups:
    """
    The cells of a grid that the preferred origins of ``events`` are in:
    squares of ``horizontal_spacing`` (m), layers between ``depth_breaks`` (m)
    and times between ``time_breaks``; None does not divide the events. Cells
    of one time that share a side are neighbours. Events without the coordinates
    it takes are left out with a warning.
    """
    spacing = horizontal_spacing
    if spacing is not None:
        spacing = positive("horizontal_spacing", spacing)
    needed = {
        "latitude": spacing,
        "longitude": spacing,
        "depth": depth_breaks,
        "time": time_breaks,
    }
    needed = [name for name, given in needed.items() if given is not None]
    origins, usable, _ = usable_origins(tables, needed)
    at = pd.Index(origins["event_id"]).get_indexer(events)
    usable = usable[at]
    _leave_out(events, usable, f"an origin with {', '.join(needed)}")
    origins = origins.iloc[at[usable]]

    directions = []
    if spacing is not None:
        latitude, longitude = origins[["latitude", "longitude"]].to_numpy(np.float64).T
        west, east = _eastward(longitude)
        middle = (latitude.min() + latitude.max()) / 2
        size = geo.metres_to_degrees(spacing)
        cell, centers = _squares(latitude, size)
        directions.append(_Direction(cell, {"latitude": centers}))
        cell, centers = _squares(east, size / np.cos(np.radians(middle)))
        centers = geo.wrap_longitude(west + centers)
        directions.append(_Direction(cell, {"longitude": centers}))
    if depth_breaks is not None:
        breaks = np.asarray(depth_breaks, dtype=np.float64)
        depth = origins["depth"].to_numpy(np.float64)
        names = ("depth_min", "depth_max")
        ends = (-np.inf, np.inf)
        directions.append(_layers("depth_breaks", names, breaks, depth, ends))
    if time_breaks is not None:
        breaks = to_datetime64(time_breaks)
        time = origins["time"].to_numpy("datetime64[ns]")
        names = ("time_min", "time_max")
        ends = ("NaT", "NaT")
        directions.append(_layers("time_breaks", names, breaks, time, ends))

    shape = tuple(len(next(iter(d.columns.values()))) for d in directions)
    count = _limited(np.prod(shape, dtype=np.float64))
    number = np.arange(count, dtype=np.int64).reshape(shape)
    row = np.full(len(events), -1, dtype=np.int64)
    row[usable] = number[tuple(d.cell for d in directions)]
    table = pd.DataFrame({"group": number.ravel()})
    for direction, index in zip(directions, np.indices(shape), strict=True):
        for name, values in direction.columns.items():
            table[name] = values[index.ravel()]
    pairs = [np.empty((0, 2), dtype=np.int64)]
    for axis in range(len(shape) - (time_breaks is not None)):  # (time is the last)
        along = np.moveaxis(number, axis, 0)
        pairs.append(np.stack([along[:-1].ravel(), along[1:].ravel()], axis=1))
    return Groups(row, table, _pairs(np.concatenate(pairs)))
