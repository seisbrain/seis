"""The mesh of a section."""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import numpy as np
import pandas as pd

from seis._seis import specfem2d as _specfem2d
from seis.core._checks import in_order, positive
from seis.core.earth import ModelLike, SectionModel, holds, model_for

#: The numbers of a material that a mesh needs.
NEEDS = ("vp", "vs", "density")

#: Those it may have: quality factors, infinite for no attenuation.
QUALITY = ("qp", "qs")


def frozen(value, dtype) -> np.ndarray:
    """A read-only copy."""
    out = np.array(value, dtype=dtype, order="C")
    out.flags.writeable = False
    return out


#: The least width of an element whose corners were moved towards an outline,
#: over that before. The time step shrinks with it.
SLIMMEST = 0.35

#: The share of a body's area that may have the wrong material.
WRONG = 0.25

#: How often every corner is moved, and how many corners away from an outline
#: they still are.
SWEEPS, REACH = 60, 4


@dataclasses.dataclass(frozen=True, eq=False)
class Mesh:
    """
    Elements that fill a section, made by `mesh()`.

    The elements are quadrilaterals in ``nz`` rows and ``nx`` columns. The
    outer sides must be vertical and the bottom flat.

    Parameters
    ----------
    x, depth : numpy.ndarray
        Where the corners are (m, and m below sea level),
        ``(nz + 1, nx + 1)``, the top row first.
    material : numpy.ndarray
        The row of ``materials`` each element is made of, ``(nz, nx)``.
    materials : pandas.DataFrame
        ``vp`` and ``vs`` (m/s, 0 for a fluid) and ``density`` (kg/m³), and
        maybe the quality factors ``qp`` and ``qs``.
    frequency_max : float
        The highest frequency (Hz) it is meant for. At it the longest side of
        an element must be no longer than one wavelength of the S waves there
        (of the P waves in a fluid).
    """

    x: np.ndarray
    depth: np.ndarray
    material: np.ndarray
    materials: pd.DataFrame
    frequency_max: float

    def __post_init__(self):
        put = object.__setattr__
        for name in ("x", "depth"):
            put(self, name, frozen(getattr(self, name), np.float64))
        put(self, "material", frozen(self.material, np.int64))
        columns = {
            c: np.ascontiguousarray(self.materials[c], dtype=np.float64) for c in NEEDS
        }
        none = np.full(len(self.materials), np.inf)
        for c in QUALITY:
            given = self.materials.get(c, none)
            columns[c] = np.ascontiguousarray(given, dtype=np.float64)
        put(self, "materials", pd.DataFrame(columns))
        put(self, "frequency_max", positive("frequency_max", self.frequency_max))
        resolved = self._check()["resolved_frequency"]
        if self.frequency_max > resolved * (1 + 1e-9):
            raise ValueError(
                "frequency_max: the elements are too large, must be at most "
                f"{resolved:.6g} Hz, got {self.frequency_max:.6g}"
            )

    def __repr__(self) -> str:
        nz, nx = self.material.shape
        return f"<Mesh of {nx} x {nz} elements, up to {self.frequency_max:g} Hz>"

    def surface(self, x) -> np.ndarray:
        """
        Where the free surface is.

        Parameters
        ----------
        x : array_like
            Places along the section (m).

        Returns
        -------
        numpy.ndarray
            The depths of the upper side of the mesh there (m below sea
            level), straight between its corners.
        """
        return np.interp(x, self.x[0], self.depth[0])

    def _arrays(self) -> tuple[np.ndarray, ...]:
        """The mesh as the binding takes it: z up, from the bottom row."""
        up = (self.x, -self.depth, self.material)
        columns = (self.materials[c].to_numpy() for c in (*NEEDS, *QUALITY))
        return *(np.ascontiguousarray(a[::-1]) for a in up), *columns

    def _check(self, *, sh: bool = False) -> dict:
        """What the binding's ``check_mesh`` measures, with the memory for P-SV
        or SH waves."""
        return _specfem2d.check_mesh(*self._arrays(), sh=sh)


class _Region(NamedTuple):
    """A body or a cavity: its name in the model, its outline, and the row of its
    material, -1 for a cavity."""

    name: str
    x: np.ndarray
    depth: np.ndarray
    row: int

    def holds(self, x: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Whether points are inside."""
        return holds(self._asdict(), x, depth)

    def nearest(self, x: np.ndarray, depth: np.ndarray):
        """The points of the outline nearest to some points."""
        best = np.full(np.shape(x), np.inf)
        near = np.array(x, dtype=float), np.array(depth, dtype=float)
        ends = zip(np.roll(self.x, 1), np.roll(self.depth, 1), strict=True)
        for (xa, da), xb, db in zip(ends, self.x, self.depth, strict=True):
            dx, dd = xb - xa, db - da
            along = ((x - xa) * dx + (depth - da) * dd) / (dx * dx + dd * dd)
            along = np.clip(along, 0.0, 1.0)
            px, pd_ = xa + along * dx, da + along * dd
            off = np.hypot(px - x, pd_ - depth)
            closer = off < best
            best = np.where(closer, off, best)
            near[0][closer], near[1][closer] = px[closer], pd_[closer]
        return near


def _lines(section: SectionModel, x_min, x_max, depth_max):
    """The two sides of the mesh, and the ``x`` and ``depth`` of the corners of the top
    of each layer and of the bottom, checked."""
    ends, bottom = in_order("x", x_min, x_max), float(depth_max)
    first, last = section._ends
    if not first <= ends[0] < ends[1] <= last:
        raise ValueError(
            f"x_min and x_max: must be from {first:g} to {last:g} m, where the lines "
            f"of the model are, got {ends[0]:g} and {ends[1]:g}"
        )
    depths = [*section.layers._values("depth_min"), bottom]
    lines = [(np.array(ends), np.full(2, depth)) for depth in depths]
    for k, line in section._lines.items():
        lines[k] = line["x"].to_numpy(), line["depth"].to_numpy()
    top = float(np.interp(lines[-2][0].clip(*ends), *lines[-2]).max())
    if not (math.isfinite(bottom) and bottom > top):
        raise ValueError(
            f"depth_max: must be below the top of the last layer ({top} m), got "
            f"{bottom}"
        )
    return ends, lines


def mesh(
    velocity_model: ModelLike,
    *,
    x_min: float,
    x_max: float,
    depth_max: float,
    frequency_max: float,
    elements_per_wavelength: float = 1.5,
) -> Mesh:
    """
    Cut a vertical section of the ground into elements.

    The rows of elements follow the layers and their lines, and the columns
    are upright. In each layer they are at most the shortest S wavelength (in
    a fluid, P) at ``frequency_max`` over ``elements_per_wavelength`` high; all
    columns are as narrow as the slowest layer and the steepest line need.
    A body is either a block of elements bent to its outline or all elements with
    their middle in it, whichever leaves less area wrong; corners move only as far
    as the elements keep a good shape. At least two elements should fit across it.

    Each layer has elements of one height from top to bottom. So below a soft
    body start a new layer of the same rock, and avoid layers with a thin end,
    which shortens all time steps.

    Parameters
    ----------
    velocity_model : SectionModel, LayeredModel, pandas.DataFrame or path
        The [earth model](../user-guide/earth_models.qmd) with ``vs`` and ``density``:
        layers, or a section with a topography, uneven layers, bodies and cavities.
        With ``qp`` and ``qs`` waves are damped, and the velocities hold at
        ``frequency_max`` over 2.5; in a fluid both must be ``inf``.
    x_min, x_max : float
        The two ends of the mesh (m along the section).
    depth_max : float
        Depth of its bottom (m below sea level).
    frequency_max : float
        The highest frequency (Hz) that must be right, about 1.5 times the
        highest useful one of a Ricker wavelet. A source may have no
        more than a few percent of its spectrum above it.
    elements_per_wavelength : float, default 1.5
        At least 1. An element has 5 points along each side, the outer ones
        shared. Around bodies elements may be longer, up to one wavelength.

    Returns
    -------
    Mesh
        The elements.

    Raises
    ------
    ValueError
        If the ends or the bottom enclose nothing or a line of the model does not reach
        from end to end, ``elements_per_wavelength`` is below 1, the mesh would have
        more than 4,000,000 elements, or a body is too small for them, would have the
        wrong material in more than a quarter of its area, or would touch the
        surface or another body that its outline does not reach.

    Examples
    --------
    ```python
    import seis
    import seis.synthetic.specfem2d as sf2

    ground = seis.LayeredModel(
        depth_min=[0, 200], vp=[1800, 3000], vs=[900, 1700], density=[2000, 2300]
    )
    mesh = sf2.mesh(ground, x_min=0, x_max=2000, depth_max=1000, frequency_max=20)
    ```
    """
    model = model_for("SPECFEM2D", velocity_model)
    section = model if isinstance(model, SectionModel) else SectionModel(model)
    (left, right), lines = _lines(section, x_min, x_max, depth_max)
    fmax = positive("frequency_max", frequency_max)
    per = positive("elements_per_wavelength", elements_per_wavelength)
    if per < 1:
        raise ValueError(f"elements_per_wavelength: must be at least 1, got {per}")
    materials = pd.DataFrame({n: section._values(n) for n in section._numbers})
    slowest = materials["vs"].where(materials["vs"] > 0, materials["vp"]).to_numpy()
    size = slowest / (fmax * per)
    n_layers = len(lines) - 1
    # the thickest place of each layer, its steepest line, and the slowest
    # material in it
    at = np.unique(np.concatenate([x for x, _ in lines]).clip(left, right))
    tops = np.array([np.interp(at, *line) for line in lines])
    thick = np.diff(tops, axis=0).max(axis=1)
    slope = np.abs(np.diff(tops, axis=1) / np.diff(at)).max(axis=1)
    steep = np.hypot(1.0, np.maximum(slope[:-1], slope[1:]))
    regions = [
        _Region(f"bodies[{i}]", b.x, b.depth, n_layers + i)
        for i, b in enumerate(section.bodies)
    ]
    regions += [
        _Region(f"cavities[{i}]", hole["x"].to_numpy(), hole["depth"].to_numpy(), -1)
        for i, hole in enumerate(section.cavities)
    ]
    # (those wholly beside or below the mesh are left out, as the ground is there)
    regions = [
        b
        for b in regions
        if b.x.min() < right and b.x.max() > left and b.depth.min() < tops[-1, 0]
    ]
    fine = size[:n_layers].copy()
    for b in regions:
        if b.row >= 0:
            met = (tops[:-1].min(axis=1) < b.depth.max()) & (
                tops[1:].max(axis=1) > b.depth.min()
            )
            fine[met] = np.minimum(fine[met], size[b.row])
    # (a hair less, so that a layer of whole elements gets no more)
    cut = lambda length, h: np.maximum(np.ceil(length / h * (1 - 1e-9)), 1)  # noqa: E731
    columns, rows = cut(right - left, (fine / steep).min()), cut(thick, fine)
    limit = _specfem2d.MAX_ELEMENTS
    if columns * rows.sum() > limit:
        raise ValueError(
            f"frequency_max: the mesh must have at most {limit} elements, "
            f"got {columns * rows.sum():.0f}; lower the frequency or the size"
        )
    rows, columns = rows.astype(int), int(columns)
    x = np.linspace(left, right, columns + 1)
    edges = np.array([np.interp(x, *line) for line in lines])
    parts = [
        np.linspace(a, b, n, endpoint=False)
        for a, b, n in zip(edges[:-1], edges[1:], rows, strict=True)
    ]
    depth = np.concatenate([*parts, edges[-1:]])
    x = np.broadcast_to(x, depth.shape).copy()
    material = np.repeat(np.arange(n_layers), rows)
    material = np.broadcast_to(material[:, None], (len(material), columns)).copy()
    if regions:
        rails = dict(zip(np.append(0, np.cumsum(rows)).tolist(), lines, strict=True))
        regions = [_clipped(b, left, right, lines) for b in regions]
        waves = slowest / fmax
        (x, depth), material = _fit(regions, x, depth, material, rails, waves)
    return Mesh(
        x=x, depth=depth, material=material, materials=materials, frequency_max=fmax
    )


def _fit(regions, x, depth, material, rails, waves):
    """The corners, moved onto the outlines of the bodies as far as the
    elements stay well shaped, and the materials of the elements. Corners on
    the lines of the layers (``rails``, by row) stay on them, and those of the
    outer sides stay there. ``waves`` are the shortest wavelengths of the
    materials, the most that an element may be long."""
    p, rows = np.array([x, depth]), np.array([b.row for b in regions])

    def laid(ways):
        """The corners with some of the bodies in the mesh, the materials, and
        the body that each element is of (-1: none)."""
        whose, most = np.full(material.shape, -1), waves[material]
        for n, (inside, _, _) in ways.items():
            whose[inside] = n
            if rows[n] >= 0:
                most[inside] = np.minimum(most[inside], waves[rows[n]])
        made = np.where(whose < 0, material, rows[whose])
        return _moved(p, ways.values(), rails, most, made >= 0), made, whose

    ways = {}
    for n, b in enumerate(regions):
        # a block of elements bent onto the outline, or the elements inside
        tries = [_steps(p, b)]
        if not tries[0][0].any():
            raise ValueError(
                f"{b.name}: holds the middle of no element; leave it out, "
                "or take smaller elements"
            )
        if (block := _block(p, b, rails)) is not None:
            tries.insert(0, block)
        wrong = [_mismatch(laid({n: t})[0], b, t[0])[0] for t in tries]
        ways[n] = tries[int(np.argmin(wrong))]
        met = None
        if ways[n][0][0].any() and not np.any(b.depth <= np.interp(b.x, *rails[0])):
            met = "the surface"
        for k in range(n):
            near = np.any(_around(ways[k][0]) & _around(ways[n][0]))
            if near and not _meet(regions[k], b):
                met = regions[k].name
        if met:
            raise ValueError(
                f"{b.name}: would touch {met} in the mesh, though its outline does "
                "not; take smaller elements (a higher elements_per_wavelength)"
            )
    p, made, whose = laid(ways)
    for n, b in enumerate(regions):
        wrong, own = _mismatch(p, b, whose == n, regions[n + 1 :])
        if wrong > WRONG * own:
            raise ValueError(
                f"{b.name}: would be {np.count_nonzero(whose == n)} elements, with "
                "more than a quarter of its area wrong; leave it out, or take smaller "
                "elements, at least two across it (a higher elements_per_wavelength)"
            )
    return p, made


def _clipped(b: _Region, left, right, lines) -> _Region:
    """The body without what is outside the mesh: its outline pushed
    straight onto the surface and the outer sides."""
    corners = np.array([b.x, b.depth])
    after = np.roll(corners, -1, axis=1)
    # (cut finely, so that it follows an uneven surface)
    length = np.hypot(*(after - corners))
    size = np.hypot(np.ptp(b.x), np.ptp(b.depth)) / 400
    n = np.maximum(np.ceil(length / size), 1).astype(int)
    parts = [
        corners[:, [k]] + (after[:, [k]] - corners[:, [k]]) * np.arange(m) / m
        for k, m in enumerate(n)
    ]
    x, depth = np.concatenate(parts, axis=1)
    x = x.clip(left, right)
    depth = np.maximum(depth, np.interp(x, *lines[0])).clip(None, lines[-1][1][0])
    apart = np.hypot(x - np.roll(x, 1), depth - np.roll(depth, 1)) > 1e-9 * size
    return b._replace(x=x[apart], depth=depth[apart])


def _around(inside):
    """The corners of the elements that are inside."""
    a = np.pad(inside, 1)
    return a[:-1, :-1] | a[:-1, 1:] | a[1:, :-1] | a[1:, 1:]


def _meet(a: _Region, b: _Region) -> bool:
    """Whether two bodies touch or lie over each other."""
    for one, other in ((a, b), (b, a)):
        x, depth = other.nearest(one.x, one.depth)
        off = np.hypot(x - one.x, depth - one.depth).min()
        if off <= 1e-6 * np.ptp(one.x) or other.holds(one.x, one.depth).any():
            return True
    return False


def _steps(p, b: _Region):
    """The elements with their middle in a body, and the corners around them
    with the places nearest to them on its outline."""
    c = [p[:, :-1, :-1], p[:, :-1, 1:], p[:, 1:, 1:], p[:, 1:, :-1]]
    inside = b.holds(*(0.25 * sum(c)))
    around = np.pad(inside, 1, mode="edge")
    four = [around[:-1, :-1], around[:-1, 1:], around[1:, :-1], around[1:, 1:]]
    held = np.any(four, axis=0) & ~np.all(four, axis=0)
    goal = p.copy()
    if len(b.x) and held.any():
        goal[:, held] = b.nearest(*p[:, held])
    return inside, held, goal


def _block(p, b: _Region, rails):
    """A block of whole rows and columns for a body, and the corners around it
    with places on its outline: those of the block's own corners are where the
    outline is furthest out along the two diagonals. None if there is none."""
    nz, nx = p.shape[1] - 1, p.shape[2] - 1
    middle = [0.5 * (a.min() + a.max()) for a in (b.x, b.depth)]
    u, v = ((a - m) / np.ptp(a) for a, m in zip((b.x, b.depth), middle, strict=True))
    # top left, top right, bottom right, bottom left
    ways = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    tips = [int(np.argmax(a * u + c * v)) for a, c in ways]
    # as wide and high as halfway between those corners and the outline
    tx = b.x[tips]
    wide = [
        0.5 * (tx[[0, 3]].mean() + b.x.min()),
        0.5 * (tx[[1, 2]].mean() + b.x.max()),
    ]
    left, right = (np.abs(p[0, 0] - w).argmin() for w in wide)
    # (heights in rows of the mesh, which may be uneven itself)
    near = np.abs(p[0, 0] - b.x[:, None]).argmin(axis=1)
    row = np.array(
        [
            np.interp(d, p[1, :, c], np.arange(nz + 1))
            for d, c in zip(b.depth, near, strict=True)
        ]
    )
    top = round(0.5 * (row[tips[:2]].mean() + row.min()))
    bottom = round(0.5 * (row[tips[2:]].mean() + row.max()))
    if right <= left or bottom <= top:
        return None
    inside = np.zeros((nz, nx), dtype=bool)
    inside[top:bottom, left:right] = True
    # around the block, and the outline from its first corner the same way
    ring = [(top, i) for i in range(left, right)]
    ring += [(k, right) for k in range(top, bottom)]
    ring += [(bottom, i) for i in range(right, left, -1)]
    ring += [(k, left) for k in range(bottom, top, -1)]
    order = np.roll(np.arange(len(b.x)), -tips[0])
    if (tips[1] - tips[0]) % len(b.x) > (tips[2] - tips[0]) % len(b.x):
        order = np.roll(order[::-1], 1)
    x, depth = b.x[order], b.depth[order]
    where = [int(np.flatnonzero(order == t)[0]) for t in tips]
    if min(np.diff(where)) <= 0:
        return None
    x, depth = np.append(x, x[0]), np.append(depth, depth[0])
    along = np.append(0.0, np.cumsum(np.hypot(np.diff(x), np.diff(depth))))
    n = [right - left, bottom - top]
    knots = np.cumsum([0, n[0], n[1], n[0], n[1]])
    # where the block's upright sides cross the line of a layer, so does the
    # outline there
    pins = dict(zip(knots.tolist(), [*along[where], along[-1]], strict=True))
    for row, line in rails.items():
        if top < row < bottom:
            below = depth > np.interp(x, *line)
            cross = np.flatnonzero(below[1:] != below[:-1])
            for knot, side in ((knots[1] + row - top, 1), (knots[3] + bottom - row, 3)):
                low, high_ = pins[int(knots[side])], pins[int(knots[side + 1])]
                here = [k for k in cross if low < along[k] < high_]
                if here:
                    pins[int(knot)] = along[here[0]]
    at = np.interp(np.arange(len(ring)), sorted(pins), [pins[k] for k in sorted(pins)])
    k, i = np.array(ring).T
    held = np.zeros((nz + 1, nx + 1), dtype=bool)
    held[k, i] = True
    goal = p.copy()
    gx, gd = np.interp(at, along, x), np.interp(at, along, depth)
    # straight sides cut corners off a round outline: the ring is widened to
    # hold the same area
    area = [
        abs(np.sum(a * np.roll(c, -1) - np.roll(a, -1) * c))
        for a, c in ((gx, gd), (b.x, b.depth))
    ]
    if area[0] > 0:
        wider = np.clip(np.sqrt(area[1] / area[0]), 1.0, 1.2)
        gx, gd = (m + wider * (a - m) for a, m in ((gx, gx.mean()), (gd, gd.mean())))
    goal[0][k, i], goal[1][k, i] = gx, gd
    return inside, held, goal


def _mismatch(p, b: _Region, inside, later=()) -> tuple[float, float]:
    """The area that is in the body but not in its elements or the other way
    round, and that of the body, both without what ``later`` ones cover: from
    points spread over each element."""
    c = [p[:, :-1, :-1], p[:, :-1, 1:], p[:, 1:, 1:], p[:, 1:, :-1]]
    low, high = (
        np.array([f(b.x), f(b.depth)])[:, None, None] for f in (np.min, np.max)
    )
    close = np.all((np.max(c, axis=0) >= low) & (np.min(c, axis=0) <= high), axis=0)
    close |= inside
    c = [a[:, close] for a in c]
    a, d = c[2] - c[0], c[3] - c[1]
    spots = (np.arange(8) + 0.5) / 8
    area = 0.5 * np.abs(a[0] * d[1] - a[1] * d[0]) / len(spots) ** 2
    wrong, own = np.zeros((2, *area.shape))
    for r in spots:
        for t in spots:
            at = (1 - r) * (1 - t) * c[0] + r * (1 - t) * c[1] + r * t * c[2]
            at += (1 - r) * t * c[3]
            here = b.holds(*at)
            for other in later:
                here &= ~other.holds(*at)
            wrong += here != inside[close]
            own += here
    return float(np.sum(area * wrong)), float(np.sum(area * own))


def _moved(p, ways, rails, most, kept):
    """The corners after those held by the bodies moved to their goals."""
    held, goal = np.zeros(p.shape[1:], dtype=bool), p.copy()
    for _, mine, places in ways:
        held |= mine
        goal[:, mine] = places[:, mine]
    if not held.any():  # (a body that covers the whole mesh)
        return p
    # the others follow them, in a window as wide as the bodies again
    rows, columns = (np.flatnonzero(held.any(axis=a)) for a in (1, 0))
    window = []
    for used, n in ((rows, held.shape[0]), (columns, held.shape[1])):
        room = max(REACH, used[-1] - used[0])
        window.append(slice(max(used[0] - room, 0), min(used[-1] + room, n) + 1))
    rails = {
        row - window[0].start: line
        for row, line in rails.items()
        if row in range(held.shape[0])[window[0]]
    }
    cells = tuple(slice(w.start, w.stop - 1) for w in window)
    out, at = p.copy(), (slice(None), *window)
    outer = [window[1].start == 0, window[1].stop >= held.shape[1]]
    out[at] = _settle(
        p[at], goal[at], held[tuple(window)], kept[cells], most[cells], rails, outer
    )
    return out


def _follow(move, held, rails, outer):
    """The move of every corner: smooth between those held and none at the
    edge of the window (`outer`: its sides are those of the section, along
    which corners may slide)."""
    from scipy.sparse import csr_array
    from scipy.sparse.linalg import spsolve

    shape = held.shape
    number = np.arange(held.size).reshape(shape)
    out = np.empty(move.shape)
    for axis in (0, 1):
        known = held.copy()
        known[[0, -1]] = True
        known[:, [0, -1]] = True
        value = np.where(held, move[axis], 0.0)
        if axis == 1:
            # corners on the sides of the section slide up and down
            for side, free in zip((0, -1), outer, strict=True):
                if free:
                    known[1:-1, side] = held[1:-1, side]
        for row in rails:
            if axis == 1:
                known[row] = True
                value[row] = 0.0
            else:
                # those of a line slide along it
                known[row, 1:-1] = held[row, 1:-1]
        if axis == 0:
            value[:, [0, -1]] = 0.0
        free = number[~known]
        index = np.full(held.size, -1)
        index[free] = np.arange(len(free))
        rows, columns, right = [], [], np.zeros(len(free))
        count = np.zeros(len(free))
        k, i = np.unravel_index(free, shape)
        for dk, di in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            a, b = k + dk, i + di
            there = (a >= 0) & (a < shape[0]) & (b >= 0) & (b < shape[1])
            count += there
            to = number[a[there], b[there]]
            me = np.flatnonzero(there)
            inner = index[to] >= 0
            rows.append(me[inner])
            columns.append(index[to[inner]])
            np.add.at(right, me[~inner], value.flat[to[~inner]])
        rows, columns = np.concatenate(rows), np.concatenate(columns)
        rows = np.append(rows, np.arange(len(free)))
        columns = np.append(columns, np.arange(len(free)))
        entries = np.append(-np.ones(len(rows) - len(free)), count)
        n = len(free)
        if n:
            matrix = csr_array((entries, (rows, columns)), shape=(n, n))
            value.flat[free] = spsolve(matrix.tocsc(), right)
        out[axis] = value
    return out


def _settle(p, goal, held, kept, most, rails, outer):
    """Move all corners towards where the ``held`` ones draw them, in turns,
    while no element that is ``kept`` gets slimmer than `SLIMMEST` or
    longer than ``most``."""
    least = _width(p) * SLIMMEST
    colours = np.add(*np.indices(held.shape) % 2 * np.array([[[1]], [[2]]]))

    def on_rails(q):
        for side, slides in zip((0, -1), outer, strict=True):
            if slides:
                q[0][:, side] = p[0][:, side]
        for row, line in rails.items():
            q[1][row] = np.interp(q[0][row], *line)
        return q

    goal = on_rails(p + _follow(goal - p, held, rails, outer))

    def well(q):
        """Whether all elements at each corner have a good shape."""
        level = np.hypot(*np.diff(q, axis=2))
        upright = np.hypot(*np.diff(q, axis=1))
        level = np.maximum(level[:-1], level[1:])
        longest = np.maximum(level, np.maximum(upright[:, :-1], upright[:, 1:]))
        good = (_width(q) >= least) & (longest <= most)
        good = np.pad(~kept | good, 1, constant_values=True)
        return good[:-1, :-1] & good[:-1, 1:] & good[1:, :-1] & good[1:, 1:]

    now = p.copy()
    for _ in range(SWEEPS):
        if np.array_equal(now, goal):
            break
        # no two corners of one colour share an element
        for colour in range(4):
            to_go = np.where(colours == colour, goal - now, 0.0)
            for part in (1.0, 0.5, 0.2):
                new = on_rails(now + part * to_go)
                good = (colours == colour) & well(new)
                now = np.where(good, new, now)
                to_go = np.where(good, 0.0, to_go)
    return now


def _width(p):
    """The least width of each element at its corners, below 0 if folded: the
    least singular value of its Jacobian."""
    c = [p[:, :-1, :-1], p[:, :-1, 1:], p[:, 1:, 1:], p[:, 1:, :-1]]
    least = np.full(c[0].shape[1:], np.inf)
    for k in range(4):
        a, b = c[(k + 1) % 4] - c[k], c[k - 1] - c[k]
        area = a[0] * b[1] - a[1] * b[0]
        total = np.sum(a * a + b * b, axis=0)
        apart = np.sqrt(np.maximum(total**2 - 4 * area**2, 0.0))
        least = np.minimum(least, area / np.sqrt(0.5 * (total + apart)))
    return least
