"""
Synthetic seismograms from a layered store: `seismograms()`,
`basis_seismograms()` and their ``_arrays`` layers.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pandas as pd

from seis._patch import Patch, Spool, get_coord
from seis._patch._convert import recorded
from seis.citations import cite
from seis.core import _warn
from seis.core._checks import positive
from seis.core._lanes import MOTION
from seis.core._params import Defaults
from seis.core.times import from_seconds, seconds_since
from seis.greens._source import (
    FORCE_ELEMENTS,
    TENSOR_ELEMENTS,
    Source,
    as_sources,
    at_origin,
    events,
    source,
)
from seis.greens._store import (
    FORCE_COMPONENTS,
    MOMENT_COMPONENTS,
    Store,
    labels,
    names,
    traces,
)
from seis.warnings import RiskySettingWarning

DEFAULTS = Defaults(
    {
        "quantity": "displacement",
        "components": "ZNE",
        "interpolation": "linear",
        "channel_prefix": "XX",
    }
)
"""The defaults of `seismograms` and `seismograms_arrays` keywords left None."""

_SLOTS = {name: i for i, name in enumerate(MOMENT_COMPONENTS + FORCE_COMPONENTS)}
_ELEMENTS = TENSOR_ELEMENTS + FORCE_ELEMENTS


_DIM_NAMES = ("source_depth", "receiver_depth", "distance")

#: The largest spacing of nodes to interpolate between linearly, in shortest S
#: wavelengths: midway between pulses a tenth of a period apart, 5 % of their
#: amplitude is lost at that frequency.
NODE_SPACING = 1 / 10

#: The origin time of a source given by its position alone.
_EPOCH = np.datetime64(0, "ns")


def _greens():
    from seis._seis import greens

    return greens


def _option(name: str, value, allowed) -> str:
    value = DEFAULTS[name] if value is None else value
    if value not in allowed:
        raise ValueError(f"{name}: must be one of {tuple(allowed)}, got {value!r}")
    return value


# ----------------------------------------------------------- node lookup


class _Plan:
    """The nodes and weights of points on a layered store, and the node
    traces they need, gathered per block."""

    def __init__(self, store: Store, points: np.ndarray, method: str):
        if not len(store):
            raise ValueError("the store is empty")
        geometry = store._index["geometry"]
        if (geometry != "layered").any():
            raise ValueError(
                "seismograms from 3D stores are not implemented yet: select the "
                "layered blocks (store.select(geometry='layered'))"
            )
        self.store = store
        self._opened: dict[int, tuple] = {}
        index = store._index
        bounds = [
            tuple(index[f"{d}_{end}"].to_numpy() for end in ("min", "max"))
            for d in _AXES
        ]
        dt = index["time_step"].to_numpy()
        dt = np.where(np.isnan(dt), np.inf, dt)  # (one sample: any rate)
        # Preferred blocks first: the highest rate, then store order.
        self.order = np.lexsort((np.arange(len(store)), dt))
        n = len(points)
        self.block = np.full((n, 8), -1, dtype=np.int64)
        self.local = np.zeros((n, 8, 3), dtype=np.int64)
        self.weight = np.zeros((n, 8))
        done = np.zeros(n, dtype=bool)
        for b in self.order:
            # The index's bounds first: only blocks holding a point open.
            box = [(lo[b], hi[b]) for lo, hi in bounds]
            inside = ~done & _inside(box, points)
            if not inside.any():
                continue
            c = _greens().corners(
                *self.axes(b), np.ascontiguousarray(points[inside]), method
            )
            self._fill(
                np.flatnonzero(inside), c, lambda idx, b=b: (np.full(len(idx), b), idx)
            )
            done |= inside
        if not done.all():
            self._lattice(points, ~done, method)

    def opened(self, b: int):
        """Block ``b``, opened once, its samples not read."""
        return self._open(b)[0]

    def axes(self, b: int) -> tuple:
        """Block ``b``'s source depths, receiver depths and distances."""
        return self._open(b)[1]

    def _open(self, b: int):
        if b not in self._opened:
            block = self.store._handles[b]
            axes = tuple(labels(block, d) for d in _AXES)
            self._opened[b] = (block, axes)
        return self._opened[b]

    def _fill(self, rows, c, owner) -> None:
        for k in range(8):
            used = k < c["count"]
            idx = c["index"][:, k, :]
            block, local = owner(idx)
            block = np.where(used, block, -1)
            r = rows[used]
            self.block[r, k] = block[used]
            self.local[r, k] = local[used]
            self.weight[r, k] = c["weight"][used, k]

    def _lattice(self, points: np.ndarray, rows: np.ndarray, method: str) -> None:
        """Points between blocks: corners on the union of the blocks' axes
        around the points, each node read from the preferred block that
        holds it."""
        which = np.flatnonzero(rows)
        near = points[which]
        every = [self.axes(b) for b in self.order]
        axes = []
        for d in range(3):
            union = np.unique(np.concatenate([a[d] for a in every]))
            lo, hi = union[0], union[-1]
            tol = 1e-9 * max(hi - lo, 1.0)
            out = (near[:, d] < lo - tol) | (near[:, d] > hi + tol)
            if out.any():
                x = near[np.flatnonzero(out)[0], d]
                raise ValueError(
                    f"{_DIM_NAMES[d]} {x} is outside the store ({lo} to {hi})"
                )
            # The nodes around the points: one beyond them on each side.
            lo = max(np.searchsorted(union, near[:, d].min(), side="right") - 1, 0)
            hi = np.searchsorted(union, near[:, d].max(), side="left") + 1
            axes.append(union[lo:hi])
        cells = math.prod(len(a) for a in axes)
        if cells > _MAX_LATTICE:
            raise ValueError(
                f"the points between the store's blocks span {cells} grid nodes "
                f"(at most {_MAX_LATTICE}): select fewer points at a time"
            )
        owner = np.full(tuple(len(a) for a in axes), -1, dtype=np.int64)
        local = np.zeros((*owner.shape, 3), dtype=np.int64)
        for b in self.order:
            here = self.axes(b)
            keep = [
                (here[d] >= axes[d][0]) & (here[d] <= axes[d][-1]) for d in range(3)
            ]
            if not all(k.any() for k in keep):
                continue
            pos = [np.searchsorted(axes[d], here[d][keep[d]]) for d in range(3)]
            grid = np.ix_(*pos)
            free = owner[grid] == -1
            owner[grid] = np.where(free, b, owner[grid])
            for d in range(3):
                shape = [1, 1, 1]
                shape[d] = -1
                at = np.broadcast_to(np.flatnonzero(keep[d]).reshape(shape), free.shape)
                local[(*grid, d)] = np.where(free, at, local[(*grid, d)])
        c = _greens().corners(*axes, np.ascontiguousarray(near), method)

        def lookup(idx):
            b = owner[idx[:, 0], idx[:, 1], idx[:, 2]]
            return b, local[idx[:, 0], idx[:, 1], idx[:, 2]]

        self._fill(which, c, lookup)
        missing = (self.block[which] < 0) & (self.weight[which] > 0)
        if missing.any():
            p = points[which[np.flatnonzero(missing.any(axis=1))[0]]]
            raise ValueError(
                f"source depth {p[0]} m, receiver depth {p[1]} m, distance {p[2]} m "
                "falls in a gap between the store's blocks"
            )

    def node_sets(self, dt_out: float | None):
        """The node traces of each block used, the corners as indices into
        them, and the output interval (that of the traces if None)."""
        sets, set_of_block = [], {}
        corner_set = np.full(self.block.shape, -1, dtype=np.int64)
        corner_node = np.full(self.block.shape, -1, dtype=np.int64)
        for b in np.unique(self.block[self.block >= 0]):
            used = self.block == b
            keys = self.local[used]
            nodes, inverse = np.unique(keys, axis=0, return_inverse=True)
            block = self.opened(b)
            at = tuple(nodes.T)
            lags = labels(block, "time")
            set_of_block[b] = len(sets)
            corner_set[used] = len(sets)
            corner_node[used] = inverse.reshape(-1)
            sets.append(
                (
                    np.ascontiguousarray(traces(block, nodes), dtype=np.float32),
                    np.ascontiguousarray(block.get_array("t0")[at], dtype=np.float64),
                    np.ascontiguousarray(
                        block.get_array("static")[at], dtype=np.float32
                    ),
                    np.array(
                        [_SLOTS[n] for n in names(block, "component")], dtype=np.int64
                    ),
                    float(lags[1] - lags[0]) if len(lags) > 1 else math.inf,
                )
            )
        used = list(set_of_block)
        if dt_out is None:
            steps = {f"{1.0 / s[4]:g}": s[4] for s in sets if math.isfinite(s[4])}
            if not steps:
                raise ValueError(
                    "give a sampling_rate: every trace used has one sample"
                )
            if len(steps) > 1:
                lowest = max(steps, key=lambda rate: steps[rate])
                raise ValueError(
                    f"sampling_rate: the store has {' and '.join(steps)} Hz at these "
                    f"distances, give one for all, such as sampling_rate={lowest}"
                )
            (dt_out,) = steps.values()
        sets = [s if math.isfinite(s[4]) else (*s[:4], dt_out) for s in sets]
        return sets, corner_set, corner_node, dt_out, used

    def components(self, blocks) -> set[str]:
        """The components every block of ``blocks`` has."""
        found = [set(names(self.opened(b), "component")) for b in blocks]
        return set.intersection(*found) if found else set()


_AXES = ("source_depth", "receiver_depth", "distance")

#: The most grid nodes of the lattice of points between blocks.
_MAX_LATTICE = 1 << 24


def _inside(axes, points: np.ndarray) -> np.ndarray:
    ok = np.ones(len(points), dtype=bool)
    for d, ax in enumerate(axes):
        lo, hi = ax[0], ax[-1]
        x = points[:, d]
        tol = 1e-9 * np.maximum(np.maximum(abs(hi - lo), np.abs(x)), 1.0)
        ok &= (x >= lo - tol) & (x <= hi + tol)
    return ok


# ------------------------------------------------------------- warnings


def _max_frequency(plan: _Plan, used) -> float:
    return float(plan.store._index["max_frequency"].iloc[list(used)].min())


def _warn_short(sources: list[Source], fmax: float, dt: float, highest: float) -> None:
    """`RiskySettingWarning`s for a store to ``fmax`` and seismograms used to
    ``highest`` (Hz)."""
    fine = [
        s
        for s in sources
        if (
            isinstance(s.source_time_function, np.ndarray)
            or (s.force is not None and s.force.ndim == 2)
        )
        and 1.0 / float(s.sampling_rate or math.inf) < dt * (1 - 1e-9)
    ]
    if fine:
        _warn.warn(
            RiskySettingWarning,
            f"{len(fine)} sources have time functions or force histories sampled "
            f"more finely than the output ({1.0 / dt:.6g} Hz): what happens within "
            "an output sample is averaged (a force pulse that returns to zero "
            "within one can vanish or come out with a wrong size); ask for a "
            "higher sampling_rate",
        )
    short = [s for s in sources if 0 < s.stf_duration() < _shortest(s) / fmax]
    if short and highest > fmax:
        shortest = min(s.stf_duration() for s in short)
        _warn.warn(
            RiskySettingWarning,
            f"{len(short)} source time functions (shortest {shortest:.6g} s) are too "
            f"short for the store's max_frequency ({fmax:.6g} Hz): below "
            f"{2.0 / fmax:.6g} s for a triangle or a boxcar, {1.0 / fmax:.6g} s for "
            "others, the seismograms hold frequencies the store does not; if you "
            "filter those out, give max_frequency=, the highest you use",
        )


def _shortest(source: Source) -> float:
    """The shortest duration a source time function should have, in periods
    of the store's ``max_frequency``. Triangles and boxcars have strong
    sidelobes: twice the inverse duration is the first zero of a triangle's
    spectrum (the second of a boxcar's)."""
    stf = source.source_time_function
    return 2.0 if isinstance(stf, str) and stf in ("triangle", "boxcar") else 1.0


def _warn_coarse(
    plan: _Plan, used, sources: list[Source], method: str, highest: float
) -> None:
    """A `RiskySettingWarning` if the nodes are far apart for seismograms used
    to ``highest`` (Hz)."""
    if method != "linear":
        return
    vs = plan.store._model["vs"].to_numpy()
    vs = vs[vs > 0]
    if not len(vs):
        return
    fmax = min(_max_frequency(plan, used), highest)
    # The source of the shortest time function sets the band (a step
    # source the store's own).
    shortest = min(s.stf_duration() for s in sources)
    if shortest > 0:
        fmax = min(fmax, 1.0 / shortest)
    tenth = NODE_SPACING * vs.min() / fmax
    worst = 0.0
    for k in range(8):
        for j in range(8):
            ok = (plan.weight[:, k] > 0) & (plan.weight[:, j] > 0)
            if not ok.any():
                continue
            for d in (0, 1, 2):
                a = _coordinate(plan, k, d)
                b = _coordinate(plan, j, d)
                worst = max(worst, float(np.nanmax(np.abs(a - b)[ok], initial=0.0)))
    if worst > tenth * (1 + 1e-9):
        _warn.warn(
            RiskySettingWarning,
            f"linear interpolation between grid nodes {worst:.6g} m apart, more than "
            f"a tenth of the shortest S wavelength ({tenth:.6g} m at "
            f"{fmax:.6g} Hz): the seismograms are approximate; use a finer store "
            "or interpolation='nearest', or if you filter them, give max_frequency=, "
            "the highest you use",
        )


def _coordinate(plan: _Plan, k: int, d: int) -> np.ndarray:
    out = np.full(len(plan.block), np.nan)
    for b in np.unique(plan.block[:, k][plan.block[:, k] >= 0]):
        rows = plan.block[:, k] == b
        out[rows] = plan.axes(b)[d][plan.local[rows, k, d]]
    return out


# ------------------------------------------------------------- the core


def _terms(sources: list[Source], dt: float, quantity: str):
    """The terms of each source for the binding, weighted for ``quantity``."""
    weigh = partial(_greens().stf_weights, quantity=quantity)
    offsets, kinds, vectors, weight_offsets, weights = [0], [], [], [0], []

    def add(kind: int, vector, w: np.ndarray) -> None:
        kinds.append(kind)
        row = np.zeros(6)
        row[: len(vector)] = vector
        vectors.append(row)
        weights.append(w)
        weight_offsets.append(weight_offsets[-1] + len(w))

    for s in sources:
        stf = s.source_time_function
        if isinstance(stf, np.ndarray):
            w = weigh("rate", dt, values=stf, sampling_rate=s.sampling_rate)
        else:
            w = weigh(stf, dt, duration=s.duration)
        if s.moment_tensor is not None:
            add(0, s.moment_tensor, w)
        if s.force is not None and s.force.ndim == 1:
            add(1, s.force, w)
        elif s.force is not None:
            for d in range(3):
                unit = np.zeros(3)
                unit[d] = 1.0
                history = np.ascontiguousarray(s.force[:, d])
                add(
                    1,
                    unit,
                    weigh("history", dt, values=history, sampling_rate=s.sampling_rate),
                )
        offsets.append(len(kinds))
    return (
        np.array(offsets, dtype=np.int64),
        np.array(kinds, dtype=np.int64),
        np.array(vectors, dtype=np.float64).reshape(-1, 6),
        np.array(weight_offsets, dtype=np.int64),
        np.concatenate(weights) if weights else np.zeros(0),
    )


def _check_components(plan: _Plan, used, sources: list[Source]) -> None:
    have = plan.components(used)
    if (
        any(s.moment_tensor is not None for s in sources)
        and not set(MOMENT_COMPONENTS) <= have
    ):
        raise ValueError("the store lacks moment-tensor components for these points")
    if any(s.force is not None for s in sources) and not set(FORCE_COMPONENTS) <= have:
        raise ValueError("the store lacks force components for these points")


def _rate(value) -> float:
    rate = float(value)
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError(f"sampling_rate: must be finite and positive, got {rate}")
    return rate


def _run(
    store: Store,
    sources: list[Source],
    rows: dict,
    groups: np.ndarray,
    rotate: np.ndarray,
    *,
    quantity: str,
    sampling_rate: float | None,
    interpolation: str,
    start: np.ndarray | None = None,
    n: int | None = None,
    check_components: bool = True,
    max_frequency: float | None = None,
):
    """Seismograms of pair rows (``source``, ``origin`` s, ``source_depth``,
    ``receiver_depth``, ``distance``, ``azimuth``, ``back_azimuth``) summed
    by ``groups`` (offsets into the rows, which are in group order)."""
    points = np.column_stack(
        [rows["source_depth"], rows["receiver_depth"], rows["distance"]]
    ).astype(np.float64)
    if sampling_rate is not None:
        sampling_rate = _rate(sampling_rate)
    plan = _Plan(store, points, interpolation)
    dt_out = None if sampling_rate is None else 1.0 / sampling_rate
    sets, corner_set, corner_node, dt, used = plan.node_sets(dt_out)
    if check_components:
        _check_components(plan, used, sources)
    highest = math.inf
    if max_frequency is not None:
        highest = positive("max_frequency", max_frequency)
        if highest > (held := _max_frequency(plan, used)) * (1 + 1e-9):
            raise ValueError(
                f"store: holds frequencies up to {held:g} Hz, and up to {highest:g} Hz "
                "are used; compute it with a higher max_frequency, or use lower ones"
            )
    _warn_short(sources, _max_frequency(plan, used), dt, highest)
    _warn_coarse(plan, used, sources, interpolation, highest)
    terms = _terms(sources, dt, quantity)
    n_groups = len(groups) - 1
    # Times relative to the earliest origin: an epoch clock would cost
    # the sample offsets their precision.
    origin = np.asarray(rows["origin"], dtype=np.float64)
    reference = float(origin.min()) if len(origin) else 0.0
    relative = origin - reference
    # Whole samples apart within the clock's own resolution are whole.
    resolution = 2 * np.spacing(np.abs(origin).max()) if len(origin) else 0.0
    whole = np.round(relative / dt) * dt
    relative = np.where(np.abs(relative - whole) <= resolution, whole, relative)
    start = (
        np.full(n_groups, np.nan)
        if start is None
        else np.asarray(start, dtype=np.float64) - reference
    )
    out = _greens().synthesize(
        sets,
        *terms,
        np.asarray(rows["source"], dtype=np.int64),
        relative,
        np.asarray(rows["azimuth"], dtype=np.float64),
        np.asarray(rows["back_azimuth"], dtype=np.float64),
        corner_set,
        corner_node,
        plan.weight,
        np.asarray(groups, dtype=np.int64),
        np.asarray(rotate, dtype=np.float64),
        start,
        dt,
        quantity,
        n,
    )
    out["start"] = out["start"] + reference
    out["sampling_rate"] = 1.0 / dt
    return out


# --------------------------------------------------------------- public


def _stations(stations, receiver_depth, datum):
    """The station table, the model top's elevation at each station (m
    above sea level: the datum, or the station's ground if None) and each
    receiver's depth below it (m)."""
    from seis.core import stations as cs

    table = cs.first_channels(cs.channel_table(stations)).reset_index(drop=True)
    if not len(table):
        raise ValueError("no stations given")
    table = cs.at_sea_level(table)
    top = cs._model_top(table, datum)
    if receiver_depth is None:
        depth = cs._depth_below(top, table)
    else:
        depth = np.full(len(table), float(receiver_depth))
    return table, top, depth


def _geometry(sources: list[Source], table: pd.DataFrame):
    from seis.core.geo import gps2dist_azimuth

    lat = np.array([s.latitude for s in sources])
    lon = np.array([s.longitude for s in sources])
    dist, az, baz = gps2dist_azimuth(
        lat[None, :],
        lon[None, :],
        table["latitude"].to_numpy(np.float64)[:, None],
        table["longitude"].to_numpy(np.float64)[:, None],
    )
    return dist, az, baz  # (station, source)


@cite("brune1970")
def seismograms(
    store: Store,
    sources,
    stations,
    *,
    quantity: str | None = None,
    components: str | None = None,
    sampling_rate: float | None = None,
    interpolation: str | None = None,
    max_frequency: float | None = None,
    receiver_depth: float | None = None,
    datum: float | None = None,
    channel_prefix: str | None = None,
) -> Spool:
    """
    Compute synthetic seismograms from a layered store.

    Each source's contribution at each station is interpolated from the
    store's basis traces (aligned on their first samples), combined for
    its moment tensor and force at the source-station azimuth, convolved
    with its source time function and rotated; the contributions of all
    sources are summed.

    Parameters
    ----------
    store : Store
        A layered store.
    sources : Source, Catalog, EventTables or list
        A `seis.greens.source()`; events, as every program takes them (event
        tables, a seis or ObsPy ``Catalog`` or ``Event``); or a list of
        either. The seismograms of all are summed. An event's source is its
        moment tensor, or its nodal plane with the scalar moment or Mw, at
        the origin its moment tensor was computed at, else its reference
        origin, timed as
        [Conventions](../about/conventions.qmd#greens-functions) say.
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        Anything `seis.core.stations.channel_table()` reads; one output per
        network and station, at its first channel's position.
    quantity : str, optional
        ``"displacement"`` (m, the default), ``"velocity"`` (m/s) or
        ``"acceleration"`` (m/s²), the store's traces convolved with the
        derivatives of the source time function; for a step source,
        central differences of the displacement.
    components : str, optional
        ``"ZNE"`` (the default) or ``"ZRT"`` (R away from the first
        source, T 90° clockwise from R seen from above, as ObsPy's
        ``rotate("NE->RT")``).
    sampling_rate : float, optional
        Output rate (Hz); that of the store's traces if None. Needed where
        the traces used have several rates. Traces at other rates are
        resampled first (low-passed at 0.45 times the new rate, zero phase,
        and interpolated, Lanczos a = 20).
    interpolation : str, optional
        ``"linear"`` (the default) in source depth, receiver depth and
        distance, or ``"nearest"``.
    max_frequency : float, optional
        The highest frequency (Hz) that you use the seismograms to, at most
        the store's; the warnings are about the band below it. Nothing is
        filtered. If None, they are about the whole band of the store.
    receiver_depth : float, optional
        Depth of every receiver below the model's top (m); if None, from
        the station's elevation and burial depth (0 where missing, with an
        `AdjustedWarning` for elevations):
        ``top - (elevation - depth)``.
    datum : float, optional
        Elevation of the model's top, the free surface (m above sea
        level). If None, each station's ground (its elevation): every
        source-station pair then sees the model below that station, the
        source ``depth + elevation`` below its top. Source depths are
        below sea level (seis's datum), so a store's source depth is
        ``depth + top``.
    channel_prefix : str, optional
        Band and instrument codes of the channels (``"XX"`` by default:
        ``XXZ``, ``XXN``, ``XXE``).

    Returns
    -------
    seis.Spool
        A ``(seed_id, time)`` patch per station, its channels the three
        components, from the earliest first sample of the contributions;
        after the window the static value holds. The codes are the
        coordinates ``network``, ``station``, ``location`` and
        ``channel`` (``spool.select(station="A", channel="*Z")``), and the
        quantity and its units the attrs ``data_type`` and ``data_units``.

    Raises
    ------
    ValueError
        For a point outside the store, a store without the components a
        source needs, traces of several rates without ``sampling_rate``, a 3D
        store, or a bad option.

    Warns
    -----
    RiskySettingWarning
        Linear interpolation between nodes far apart for the frequencies.
        A triangle or boxcar shorter than 2 periods of the store's highest
        frequency, or another source time function shorter than 1, unless
        ``max_frequency`` says that you use lower frequencies only.

    Examples
    --------
    ```python
    import pandas as pd
    from seis import greens

    store = greens.wholespace.compute(
        vp=6000.0, vs=3464.0, density=2700.0, source_depths=[8000.0],
        distances=[0.0, 5000.0, 10000.0], sampling_rate=50.0,
    )
    src = greens.source(
        0.0, 0.0, 8000.0, "2020-01-01",
        moment_tensor=[1e15, -1e15, 0.0, 0.0, 0.0, 0.0],
        source_time_function="triangle", duration=0.5,
    )
    stations = pd.DataFrame(
        {"network": ["XX"], "station": ["A"], "latitude": [0.05],
         "longitude": [0.0], "elevation": [0.0]}
    )
    spool = greens.seismograms(store, src, stations, quantity="velocity")
    ```
    """
    quantity = _option("quantity", quantity, MOTION)
    components = _option("components", components, ("ZNE", "ZRT"))
    interpolation = _option("interpolation", interpolation, ("linear", "nearest"))
    prefix = DEFAULTS["channel_prefix"] if channel_prefix is None else channel_prefix
    if not isinstance(prefix, str) or len(prefix) != 2:
        raise ValueError(f"channel_prefix: must be 2 characters, got {prefix!r}")
    srcs = as_sources(sources)
    table, top, depth = _stations(stations, receiver_depth, datum)
    dist, az, baz = _geometry(srcs, table)
    ns, nr = len(srcs), len(table)
    times = np.array([s.time for s in srcs])
    reference = times.min()
    origin = seconds_since(times, reference)
    rows = {
        "source": np.tile(np.arange(ns), nr),
        "origin": np.tile(origin, nr),
        "source_depth": (
            np.array([s.depth for s in srcs])[None, :] + top[:, None]
        ).reshape(-1),
        "receiver_depth": np.repeat(depth, ns),
        "distance": dist.reshape(-1),
        "azimuth": az.reshape(-1),
        "back_azimuth": baz.reshape(-1),
    }
    rotate = baz[:, 0] if components == "ZRT" else np.full(nr, np.nan)
    out = _run(
        store,
        srcs,
        rows,
        np.arange(nr + 1) * ns,
        rotate,
        quantity=quantity,
        sampling_rate=sampling_rate,
        interpolation=interpolation,
        max_frequency=max_frequency,
    )
    step = 1.0 / out["sampling_rate"]
    starts = from_seconds(out["start"], reference)
    sites = table[["network", "station", "location"]].to_numpy().tolist()
    channels = [prefix + name for name in components]
    attrs = {"data_units": MOTION[quantity], "data_type": quantity}
    return Spool(
        Patch(
            out["data"][g, :, :n],
            recorded([[*sites[g], channel] for channel in channels])
            | {"time": get_coord(start=starts[g], step=step, shape=n)},
            ("seed_id", "time"),
            attrs,
        )
        for g, n in enumerate(out["n"])
    )


def _array(value, name: str, n: int | None = None) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
    if arr.ndim != 1 or (n is not None and len(arr) not in (1, n)):
        raise ValueError(f"{name}: must be a scalar or one value per row")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: must be finite")
    return arr if n is None else np.broadcast_to(arr, (n,))


def _vectors(value, name: str, width: int) -> np.ndarray | None:
    """``value`` as one row of ``width`` or ``(n, width)`` rows."""
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim not in (1, 2) or arr.shape[-1] != width:
        raise ValueError(
            f"{name}: must have {width} values, or one row of {width} per row, "
            f"not shape {arr.shape}"
        )
    return arr


@cite("brune1970")
def seismograms_arrays(
    store: Store,
    *,
    source_depth,
    receiver_depth,
    distance,
    azimuth,
    back_azimuth=None,
    origin_time=None,
    moment_tensor=None,
    force=None,
    group=None,
    source_time_function=None,
    duration: float | None = None,
    stf_sampling_rate: float | None = None,
    quantity: str | None = None,
    components: str | None = None,
    sampling_rate: float | None = None,
    interpolation: str | None = None,
    max_frequency: float | None = None,
) -> dict:
    """
    Compute synthetic seismograms of source-receiver rows from a layered
    store, as arrays.

    Each row is one source seen at one receiver; rows of one ``group``
    are summed into one output.

    Parameters
    ----------
    store : Store
        A layered store.
    source_depth, receiver_depth, distance : array_like of float
        Per row (or one for all): depths (m, positive down) and horizontal
        distance (m).
    azimuth : array_like of float
        Azimuth from the source to the receiver (degrees clockwise from
        north).
    back_azimuth : array_like of float, optional
        Back azimuth at the receiver (degrees); ``azimuth + 180`` if None.
    origin_time : array_like of float, optional
        Origin time of each row's source (s, any clock); 0 if None.
    moment_tensor : array_like, optional
        (rows, 6) or (6,): N·m, in QuakeML's r, t, p order Mrr, Mtt, Mpp,
        Mrt, Mrp, Mtp, with r up, t south, p east
        ([Conventions](../about/conventions.qmd#moment-tensors-and-forces)).
    force : array_like, optional
        (rows, 3) or (3,): N, east, north, up.
    group : array_like of int, optional
        The output of each row; each row its own if None.
    source_time_function, duration, stf_sampling_rate : optional
        The source time function of every row, as for
        `seis.greens.source()`: ``duration`` in s, ``stf_sampling_rate``
        (its ``sampling_rate``) in Hz.
    quantity, components, sampling_rate, interpolation, max_frequency : optional
        As for `seismograms()` (``components="ZRT"`` rotates each group for
        the back azimuth of its first row).

    Returns
    -------
    dict
        ``data`` (group, component, time; float64, shorter outputs
        extended with their final value), ``start`` (time of each group's
        first sample, s, on the clock of ``origin_time``), ``n`` (samples
        of each group, int64), ``group`` (the group labels, sorted),
        ``sampling_rate`` (Hz) and ``components`` (str).
    """
    quantity = _option("quantity", quantity, MOTION)
    components = _option("components", components, ("ZNE", "ZRT"))
    interpolation = _option("interpolation", interpolation, ("linear", "nearest"))
    if moment_tensor is None and force is None:
        raise ValueError("give a moment_tensor, a force or both")
    m_rows = _vectors(moment_tensor, "moment_tensor", 6)
    f_rows = _vectors(force, "force", 3)
    per_row = [source_depth, receiver_depth, distance, azimuth]
    per_row += [v for v in (back_azimuth, origin_time, group) if v is not None]
    lengths = [len(np.atleast_1d(v)) for v in per_row]
    lengths += [len(v) for v in (m_rows, f_rows) if v is not None and v.ndim == 2]
    n = max(lengths)
    sd = _array(source_depth, "source_depth", n)
    rd = _array(receiver_depth, "receiver_depth", n)
    dist = _array(distance, "distance", n)
    az = _array(azimuth, "azimuth", n)
    baz = (
        az + 180.0 if back_azimuth is None else _array(back_azimuth, "back_azimuth", n)
    )
    origin = (
        np.zeros(n) if origin_time is None else _array(origin_time, "origin_time", n)
    )
    try:
        mt = None if m_rows is None else np.broadcast_to(m_rows, (n, 6))
        f = None if f_rows is None else np.broadcast_to(f_rows, (n, 3))
    except ValueError:
        raise ValueError(
            "moment_tensor and force need one row, or one row per row"
        ) from None
    labels = np.arange(n) if group is None else np.asarray(group)
    if labels.shape != (n,):
        raise ValueError("group: must have one value per row")
    unique, inverse = np.unique(labels, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    sources = [
        _row_source(
            None if mt is None else mt[i],
            None if f is None else f[i],
            source_time_function,
            duration,
            stf_sampling_rate,
        )
        for i in order
    ]
    rows = {
        "source": np.arange(n),
        "origin": origin[order],
        "source_depth": sd[order],
        "receiver_depth": rd[order],
        "distance": dist[order],
        "azimuth": az[order],
        "back_azimuth": baz[order],
    }
    counts = np.bincount(inverse, minlength=len(unique))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    rotate = (
        baz[order][offsets[:-1]]
        if components == "ZRT"
        else np.full(len(unique), np.nan)
    )
    out = _run(
        store,
        sources,
        rows,
        offsets,
        rotate,
        quantity=quantity,
        sampling_rate=sampling_rate,
        interpolation=interpolation,
        max_frequency=max_frequency,
    )
    out["group"] = unique
    out["components"] = components
    return out


def _row_source(mt, force, stf, duration, sampling_rate) -> Source:
    return source(
        0.0,
        0.0,
        0.0,
        0.0,
        moment_tensor=mt,
        force=force,
        source_time_function=stf,
        duration=duration,
        sampling_rate=sampling_rate,
    )


def _elements(plan_components: set[str], elements) -> list[str]:
    if elements is None:
        out = []
        if set(MOMENT_COMPONENTS) <= plan_components:
            out += TENSOR_ELEMENTS
        if set(FORCE_COMPONENTS) <= plan_components:
            out += FORCE_ELEMENTS
        return out
    out = list(elements)
    unknown = [e for e in out if e not in _ELEMENTS]
    if unknown or not out or len(set(out)) != len(out):
        raise ValueError(f"elements: must be distinct names of {_ELEMENTS}, got {out}")
    return out


def _unit(element: str, stf, duration, sampling_rate) -> Source:
    i = _ELEMENTS.index(element)
    vector = np.zeros(6 if i < 6 else 3)
    vector[i if i < 6 else i - 6] = 1.0
    return _row_source(
        vector if i < 6 else None,
        vector if i >= 6 else None,
        stf,
        duration,
        sampling_rate,
    )


@cite("brune1970")
def basis_seismograms_arrays(
    store: Store,
    *,
    source_depth,
    receiver_depth,
    distance,
    azimuth,
    back_azimuth=None,
    elements=None,
    source_time_function=None,
    duration: float | None = None,
    stf_sampling_rate: float | None = None,
    quantity: str | None = None,
    components: str | None = None,
    sampling_rate: float | None = None,
    interpolation: str | None = None,
    max_frequency: float | None = None,
    start=None,
    npts: int | None = None,
) -> dict:
    """
    Compute the seismograms of unit moment-tensor and force elements at
    receivers, as arrays: the design matrix of a moment-tensor inversion.

    Parameters
    ----------
    store : Store
        A layered store.
    source_depth, receiver_depth, distance, azimuth : array_like of float
        Per receiver (or one for all): source and receiver depths below
        the model's top and distance (m), azimuth from the source
        (degrees).
    back_azimuth : array_like of float, optional
        At each receiver (degrees); ``azimuth + 180`` if None.
    elements : sequence of str, optional
        Of ``Mrr Mtt Mpp Mrt Mrp Mtp`` (1 N·m each, QuakeML's r, t, p order) and
        ``Fe Fn Fz`` (1 N east, north, up); those the store has components
        for if None.
    source_time_function, duration, stf_sampling_rate : optional
        The elements' source time function, as for `seismograms_arrays()`
        (``duration`` in s, ``stf_sampling_rate`` in Hz): a step at the
        origin time by default.
    quantity, components, sampling_rate, interpolation, max_frequency : optional
        As for `seismograms()`.
    start : float or array_like of float, optional
        Per receiver (or one for all): the time of the first sample after
        the origin time (s), so that several calls share one time axis
        (zero before the store's traces begin, their final value after
        they end); the store trace's own start if None.
    npts : int, optional
        Samples per receiver; as many as the longest trace if None.

    Returns
    -------
    dict
        ``data`` (receiver, component, element, time; every receiver as
        long as the longest, extended with its final values), ``t0`` (time
        of each receiver's first sample after the origin time, s),
        ``elements``, ``components`` and ``sampling_rate``.
    """
    quantity = _option("quantity", quantity, MOTION)
    components = _option("components", components, ("ZNE", "ZRT"))
    interpolation = _option("interpolation", interpolation, ("linear", "nearest"))
    per_receiver = (source_depth, receiver_depth, distance, azimuth)
    n = max(len(np.atleast_1d(v)) for v in per_receiver)
    sd = _array(source_depth, "source_depth", n)
    rd = _array(receiver_depth, "receiver_depth", n)
    dist = _array(distance, "distance", n)
    az = _array(azimuth, "azimuth", n)
    baz = (
        az + 180.0 if back_azimuth is None else _array(back_azimuth, "back_azimuth", n)
    )
    points = np.column_stack([sd, rd, dist])
    plan = _Plan(store, points, interpolation)
    used = np.unique(plan.block[plan.block >= 0])
    wanted = _elements(plan.components(used), elements)
    if not wanted:
        raise ValueError("the store has neither moment-tensor nor force components")
    sources = [
        _unit(e, source_time_function, duration, stf_sampling_rate) for e in wanted
    ]
    ne = len(sources)
    # Pair (receiver r, element e) is row r * ne + e, its own group.
    rows = {
        "source": np.tile(np.arange(ne), n),
        "origin": np.zeros(n * ne),
        "source_depth": np.repeat(sd, ne),
        "receiver_depth": np.repeat(rd, ne),
        "distance": np.repeat(dist, ne),
        "azimuth": np.repeat(az, ne),
        "back_azimuth": np.repeat(baz, ne),
    }
    rotate = np.repeat(baz, ne) if components == "ZRT" else np.full(n * ne, np.nan)
    if npts is not None and (isinstance(npts, bool) or int(npts) != npts or npts < 1):
        raise ValueError(f"npts: must be a positive integer, got {npts!r}")
    out = _run(
        store,
        sources,
        rows,
        np.arange(n * ne + 1),
        rotate,
        quantity=quantity,
        sampling_rate=sampling_rate,
        interpolation=interpolation,
        start=None if start is None else np.repeat(_array(start, "start", n), ne),
        n=None if npts is None else int(npts),
        max_frequency=max_frequency,
    )
    start = out["start"].reshape(n, ne)[:, 0]
    data = out["data"].reshape(n, ne, 3, -1).transpose(0, 2, 1, 3)
    return {
        "data": data,
        "t0": start,
        "elements": wanted,
        "components": components,
        "sampling_rate": out["sampling_rate"],
    }


@cite("brune1970")
def basis_seismograms(
    store: Store,
    location,
    stations,
    *,
    elements=None,
    source_time_function=None,
    duration: float | None = None,
    stf_sampling_rate: float | None = None,
    quantity: str | None = None,
    components: str | None = None,
    sampling_rate: float | None = None,
    interpolation: str | None = None,
    max_frequency: float | None = None,
    receiver_depth: float | None = None,
    datum: float | None = None,
) -> Patch:
    """
    Compute the seismograms of unit moment-tensor and force elements at
    stations: the design matrix of a moment-tensor inversion.

    Parameters
    ----------
    store : Store
        A layered store.
    location : Source, Event, EventTables or tuple
        Where the source is: a `seis.greens.source()` (its position, depth
        and origin time); one event, as `seismograms()` takes them (its
        origin as there, the source time function timed as
        [Conventions](../about/conventions.qmd#greens-functions) say); or
        ``(latitude, longitude, depth)`` (degrees, m) with the origin time
        1970-01-01.
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        As for `seismograms()`.
    elements : sequence of str, optional
        Of ``Mrr Mtt Mpp Mrt Mrp Mtp`` (1 N·m each, QuakeML's r, t, p order) and
        ``Fe Fn Fz`` (1 N east, north, up); those the store has components
        for if None.
    source_time_function : str or array_like, optional
        ``"step"`` (the default), ``"triangle"``, ``"boxcar"`` or
        ``"brune"`` with a `duration` (s), or a moment-rate array of unit
        area sampled at `stf_sampling_rate` (Hz), as `seis.greens.source()`.
    duration, stf_sampling_rate : float, optional
        Duration of a named shape (s) and sampling rate of an array (Hz);
        see `source_time_function`.
    quantity, components, sampling_rate, interpolation, max_frequency : optional
        As for `seismograms()`.
    receiver_depth, datum : float, optional
        Receiver depth below the model's top and the top's elevation (m),
        as for `seismograms()`.

    Returns
    -------
    seis.Patch
        Dims (station, component, element, time): ``station`` the
        ``NET.STA.LOC`` ids, ``time`` the lag (s) from ``t0``, a
        coordinate along ``station`` with the time of each station's first
        sample after the origin time (s); ``attrs`` hold ``origin_time``
        (ISO text: the start of the source time function), ``quantity``
        and ``sampling_rate``. A source's seismograms are
        ``np.einsum("scet,e->sct", basis.data, m)`` with ``m`` the elements'
        values.
    """
    if isinstance(location, Source):
        src = location
    elif isinstance(location, tuple):
        if len(location) != 3:
            raise ValueError("location: must be (latitude, longitude, depth)")
        src = source(*location, _EPOCH, moment_tensor=np.zeros(6))
    else:
        found = events(location)
        if len(found) != 1:
            raise ValueError(f"location: must be one event, got {len(found)}")
        # Its origin only (a design matrix is for the mechanism unknown),
        # the one its seismograms() would use, with the keyword function.
        src = at_origin(
            found[0].origin,
            moment_tensor=np.zeros(6),
            source_time_function=source_time_function,
            duration=duration,
            sampling_rate=stf_sampling_rate,
        )
    table, top, rdepth = _stations(stations, receiver_depth, datum)
    dist, az, baz = _geometry([src], table)
    out = basis_seismograms_arrays(
        store,
        source_depth=src.depth + top,
        receiver_depth=rdepth,
        distance=dist[:, 0],
        azimuth=az[:, 0],
        back_azimuth=baz[:, 0],
        elements=elements,
        source_time_function=source_time_function,
        duration=duration,
        stf_sampling_rate=stf_sampling_rate,
        quantity=quantity,
        components=components,
        sampling_rate=sampling_rate,
        interpolation=interpolation,
        max_frequency=max_frequency,
    )
    ids = [
        f"{r.network}.{r.station}.{r.location}" for r in table.itertuples(index=False)
    ]
    nt = out["data"].shape[-1]
    return Patch(
        out["data"],
        coords={
            "station": ids,
            "component": list(out["components"]),
            "element": list(out["elements"]),
            "time": get_coord(start=0.0, step=1.0 / out["sampling_rate"], shape=nt),
            "t0": ("station", out["t0"]),
        },
        dims=("station", "component", "element", "time"),
        attrs={
            "origin_time": str(src.time),
            "quantity": _option("quantity", quantity, MOTION),
            "sampling_rate": float(out["sampling_rate"]),
        },
    )


def point_traces(
    store: Store,
    *,
    source_depth,
    distance,
    receiver_depth,
    interpolation,
    sampling_rate,
) -> Patch:
    """`Store.traces()`."""
    method = _option("interpolation", interpolation, ("linear", "nearest"))
    if receiver_depth is None:
        depths = np.unique(store._index[["receiver_depth_min", "receiver_depth_max"]])
        if len(depths) != 1:
            raise ValueError(
                "the store has several receiver depths: give receiver_depth"
            )
        receiver_depth = float(depths[0])
    point = np.array([[float(source_depth), float(receiver_depth), float(distance)]])
    plan = _Plan(store, point, method)
    dt_out = None if sampling_rate is None else 1.0 / _rate(sampling_rate)
    sets, corner_set, corner_node, dt, _ = plan.node_sets(dt_out)
    out = _greens().interpolate(sets, corner_set, corner_node, plan.weight, dt)
    known = MOMENT_COMPONENTS + FORCE_COMPONENTS
    start = from_seconds(float(out["t0"]), _EPOCH)[()]
    channels = [known[s] for s in out["slots"]]
    patch = Patch.from_timeseries(out["data"], start=start, step=dt, channel=channels)
    return patch.update_attrs(data_type="displacement")
