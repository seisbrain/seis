"""
Earth models: which material is at each place.

The material is up to five numbers with the same names everywhere: ``vp`` and ``vs``
(m/s), ``density`` (kg/m³) and the quality factors ``qp`` and ``qs``. One of four
geometries says where it is: flat layers (`LayeredModel`), points with straight lines
between them (`GradientModel`), a vertical section with a topography and bodies
(`SectionModel`), or a grid of cells (`GridModel`). Depths are m below sea level.

```python
import seis

crust = seis.LayeredModel(depth_min=[0, 4000], vp=[5000, 6000], vs=[2900, 3500])
crust.at(depth=5000)["vs"]  # 3500.0
```

Every program takes one as its ``velocity_model``, or a table of layers, or the path of
a file: `to_model()` makes a model of each, and `model_for()` checks whether the program
can take it. The guide [Earth models](../user-guide/earth_models.qmd) has more.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from abc import abstractmethod
from collections.abc import Callable
from typing import Any, NamedTuple, Self

import numpy as np
import pandas as pd

import seis.warnings as sw
from seis._patch import Coord, Patch, get_coord
from seis.citations import cite
from seis.core import _warn
from seis.core._checks import each, floats, positive, require_columns, warn_km
from seis.core._keys import is_path
from seis.core.grid import DIMS_3D, evenly_spaced, make_grid
from seis.core.proj import as_projection

__all__ = [
    "Body",
    "GradientModel",
    "GridModel",
    "LayeredModel",
    "SectionModel",
    "density_from_vp",
    "vp_from_vs",
]

_FINITE = "finite and positive", lambda x, vp: (x > 0) & (x < np.inf)
_QUALITY = "positive, inf for no attenuation", lambda x, vp: x > 0
#: The numbers of a material, in the order of their columns: the unit, what the values
#: must be, and which of them are that, given those of ``vp`` at the same places.
MATERIAL: dict[str, tuple[str | None, str, Callable]] = {
    "vp": ("m/s", *_FINITE),
    "vs": (
        "m/s",
        "at least 0 (a fluid) and below vp",
        lambda x, vp: (x >= 0) & (x < vp),
    ),
    "density": ("kg/m³", *_FINITE),
    "qp": (None, *_QUALITY),
    "qs": (None, *_QUALITY),
}
#: The units of papers: values that are all below these limits are in them (or ``vs``
#: is a ratio).
_PAPERS = {"vp": ("km/s", 50), "vs": ("km/s", 10), "density": ("g/cm³", 50)}


def _material(given: dict, shape: tuple[int, ...], of: str) -> dict[str, np.ndarray]:
    """The numbers of a material among the ``given`` arguments, checked, without those
    that are None: arrays of ``shape``, of a number for each of the ``of`` or one for
    all. An array that somebody can write to, or its owner, is copied."""
    numbers: dict[str, np.ndarray] = {}
    for name, (unit, rule, good) in MATERIAL.items():
        if given[name] is None and name != "vp":
            continue
        x = np.asanyarray(given[name])
        if type(x) is not np.ndarray or x.dtype not in (np.float32, np.float64):
            x = floats(x.ravel(), name).reshape(x.shape)
        if x.shape not in ((), shape):
            size = f", or one for each of the {' x '.join(map(str, shape))} {of}"
            raise ValueError(
                f"{name}: must be one number{size if shape else ''}, got an array of "
                f"shape {x.shape}"
            )
        if x.flags.writeable or getattr(x.base, "flags", x.flags).writeable:
            x = x.copy()
            x.flags.writeable = False
        x = numbers[name] = np.broadcast_to(x, shape)
        each(name, x, good(x, numbers["vp"]), f"must be {rule}")
        theirs, limit = _PAPERS.get(name, ("", 0))
        if 0 < (most := x.max()) < limit:
            raise ValueError(
                f"{name}: must be in {unit}, got at most {most:g} ({theirs}?)"
            )
    return numbers


def _depths(name: str, values, good: Callable, rule: str) -> np.ndarray:
    """The depths of layers or points, from the top down: ``good`` compares each with
    the one before."""
    x = floats(np.atleast_1d(values), name)
    if not len(x):
        raise ValueError(f"{name}: must be at least one depth")
    each(name, x, np.isfinite(x), "must be finite")
    each(name, x, np.append(True, good(x[1:], x[:-1])), rule)
    return x


def _places(**coordinates) -> list[np.ndarray]:
    """The coordinates (m) that a model is asked for, finite and of one shape."""
    places = {n: np.asarray(x, dtype=np.float64) for n, x in coordinates.items()}
    for name, x in places.items():
        each(name, x, np.isfinite(x), "must be finite")
    return list(np.broadcast_arrays(*places.values()))


def _answer(numbers: dict) -> dict[str, Any]:
    """What `at()` returns: arrays, or floats for a single place."""
    return {n: x if np.ndim(x) else float(x) for n, x in numbers.items()}


# --------------------------------------------------------------- the models


class _Model:
    """What the four kinds of models share. ``_args`` holds the checked arguments by
    name, as a table or a dict."""

    _args: Any

    def __setattr__(self, name: str, value) -> None:
        raise AttributeError(
            f"a {type(self).__name__} never changes: replace() makes a changed copy"
        )

    @property
    def _numbers(self) -> list[str]:
        """The names of the numbers that the model has."""
        return [n for n in MATERIAL if n in self._args]

    def _values(self, name: str) -> np.ndarray:
        """All values of one of its numbers."""
        return np.asarray(self._args[name])

    def replace(self, **changes) -> Self:
        """
        Make a copy with some of the arguments changed.

        Parameters
        ----------
        **changes
            Arguments as the class takes them: ``qp=600`` for all layers, or
            ``qp=[300, 600]`` for each. None takes one away.

        Returns
        -------
        LayeredModel, GradientModel, SectionModel or GridModel
            The new model, of the same class.

        Examples
        --------
        ```python
        import seis

        rock = seis.LayeredModel(depth_min=0, vp=6000, vs=3500, density=2700)
        rock = rock.replace(qp=600, qs=300)
        ```
        """
        return type(self)(**{**self._args, **changes})


class _Table(_Model):
    """A model that changes with depth alone: a table."""

    def __init__(self, columns: dict):
        table = pd.DataFrame(columns)
        numbers = dict.fromkeys(table.columns.intersection([*MATERIAL]), np.float64)
        vars(self)["_args"] = table.astype(numbers)

    def __repr__(self) -> str:
        return f"{type(self).__name__}:\n{self._args}"

    def to_frame(self) -> pd.DataFrame:
        """
        Get the model as a table, to look at or to change.

        Every program takes a table of layers in place of the model. A model of a
        table is ``seis.LayeredModel(**table)`` or ``seis.GradientModel(**table)``.

        Returns
        -------
        pandas.DataFrame
            A row for each layer or point, with the arguments of the class as columns.

        Examples
        --------
        ```python
        import seis

        crust = seis.LayeredModel(depth_min=[0, 4000], vp=[5000, 6000])
        layers = crust.to_frame()
        layers.loc[1, "vp"] = 6100
        ```
        """
        return self._args.copy()

    @abstractmethod
    def _find(self, name: str, depth: np.ndarray) -> np.ndarray:
        """One of its numbers at some depths."""

    def at(self, *, depth) -> dict[str, Any]:
        """
        Get the material at a depth.

        Parameters
        ----------
        depth : float or array_like
            Depth (m below sea level). At a boundary the lower side counts.

        Returns
        -------
        dict
            The numbers that the model has, by name: floats, or arrays of the shape of
            ``depth``.
        """
        [depth] = _places(depth=depth)
        return _answer({n: self._find(n, depth) for n in self._numbers})


class LayeredModel(_Table):
    """
    Flat layers, each of one material.

    The first layer reaches up to the highest station, and the last one has no end.

    Parameters
    ----------
    depth_min : array_like
        Depth of the top of each layer (m below sea level), from the top down.
    vp : array_like or float
        P velocity (m/s): one for each layer or, as in all below, one for all.
    vs : array_like or float, optional
        S velocity (m/s), 0 in a fluid.
    density : array_like or float, optional
        Density (kg/m³).
    qp, qs : array_like or float, optional
        Quality factors of P and S waves, ``inf`` for no attenuation.

    Raises
    ------
    ValueError
        If the depths don't increase, or a number is none of a material, such as an S
        velocity above that of P, or a velocity in km/s.

    Examples
    --------
    ```python
    import numpy as np
    import seis

    vp = 1000 * np.array([5.0, 6.0, 6.6])
    crust = seis.LayeredModel(depth_min=[0, 4000, 15000], vp=vp, vs=vp / 1.73)
    ```
    """

    def __init__(self, *, depth_min, vp, vs=None, density=None, qp=None, qs=None):
        given, rule = locals(), "must be below the top of the layer above"
        top = _depths("depth_min", depth_min, np.greater, rule)
        super().__init__({"depth_min": top, **_material(given, top.shape, "layers")})

    def _find(self, name: str, depth: np.ndarray) -> np.ndarray:
        row = np.searchsorted(self._args["depth_min"].to_numpy(), depth, side="right")
        return self._values(name)[np.maximum(row - 1, 0)]

    def to_grid(self, *, x, y, depth, projection) -> GridModel:
        """
        Put the layers on a grid.

        A cell gets the material at the depth of its middle, as in the grids of
        NonLinLoc's Vel2Grid.

        Parameters
        ----------
        x, y, depth : array_like or Coord
            The nodes of the grid (m), as `seis.GridModel` takes them.
        projection : seis.core.proj.Projection or str
            Where x and y are.

        Returns
        -------
        GridModel
            The model on the grid.
        """
        axes = _axes(x=x, y=y, depth=depth)
        z, shape = axes["depth"], tuple(axis.size for axis in axes.values())
        steps = np.full(z.size, z.step)
        steps[0] = z.min() + z.step / 2
        # (added up as Vel2Grid steps its depth, for its values bit for bit)
        column = self.at(depth=np.add.accumulate(steps))
        numbers = {
            n: np.ascontiguousarray(np.broadcast_to(v, shape))
            for n, v in column.items()
        }
        return GridModel(**axes, projection=projection, **numbers)


#: The boundaries that a `GradientModel` may name, as TauP names its phases by them.
BOUNDARIES = ("moho", "cmb", "iocb")


class GradientModel(_Table):
    """
    Points at depths, between which the material changes linearly.

    Two points at one depth are a boundary. Above the first point and below the last
    the material stays the same.

    Parameters
    ----------
    depth : array_like
        Depth of each point (m below sea level), from the top down.
    vp : array_like or float
        P velocity (m/s): one for each point or, as in all below, one for all.
    vs, density, qp, qs : array_like or float, optional
        S velocity (m/s), density (kg/m³) and quality factors, as in `LayeredModel()`.
    discontinuity : sequence of str, optional
        For a planet, whose last point is its centre: ``"moho"``, ``"cmb"`` or
        ``"iocb"`` at a point of that boundary, ``""`` at the others. TauP names its
        phases by them.

    Raises
    ------
    ValueError
        If a depth is above the one before, or a number is none of a material, such as
        an S velocity above that of P, or a velocity in km/s.

    Examples
    --------
    ```python
    import seis

    ramp = seis.GradientModel(depth=[0, 30000], vp=[5000, 7000], vs=[2900, 4000])
    ramp.at(depth=15000)["vp"]  # 6000.0
    ```
    """

    def __init__(
        self, *, depth, vp, vs=None, density=None, qp=None, qs=None, discontinuity=None
    ):
        given, rule = locals(), "must not be above the point before"
        z = _depths("depth", depth, np.greater_equal, rule)
        columns = {"depth": z, **_material(given, z.shape, "points")}
        if discontinuity is not None:
            names = pd.Series([*discontinuity], dtype="str").fillna("")
            if len(names) != len(z):
                raise ValueError(
                    f"discontinuity: must be a text for each of the {len(z)} points, "
                    f"got {len(names)}"
                )
            columns["discontinuity"] = names
        super().__init__(columns)
        self._boundaries()  # (checks them)

    def _boundaries(self) -> dict[str, float]:
        """The depths (m) of the boundaries that ``discontinuity`` names."""
        found: dict[str, float] = {}
        names = self._args.get("discontinuity", [])
        for z, text in zip(self._args["depth"], names, strict=False):
            for name in text.split():
                if name not in BOUNDARIES or found.setdefault(name, z) != z:
                    raise ValueError(
                        f"discontinuity: must be {', '.join(BOUNDARIES)} or empty, and "
                        f"each at one depth, got {name!r} at {z:g} m"
                    )
        return found

    def _find(self, name: str, depth: np.ndarray) -> np.ndarray:
        return np.interp(depth, self._args["depth"].to_numpy(), self._values(name))

    def to_layers(self, step: float | None = None) -> LayeredModel:
        """
        Cut the gradients into layers, for a program that takes only layers.

        Each has the material at the depth of its middle. Neighbours of the same
        material are one layer.

        Parameters
        ----------
        step : float, optional
            The most that a layer in a gradient may be thick (m). Needed where the
            model has gradients.

        Returns
        -------
        LayeredModel
            The layers. The last has the material of the last point.

        Raises
        ------
        ValueError
            If the model has gradients and there is no ``step``.
        """
        thickest = None if step is None else positive("step", step)
        depth, points = self._args["depth"].to_numpy(), self._args[self._numbers]
        rows = []
        for k in np.flatnonzero(np.diff(depth)):
            z, a, b, n = depth[k], points.iloc[k], points.iloc[k + 1], 1
            if (a != b).any():
                if thickest is None:
                    raise ValueError(
                        "step: must be given, as the model has gradients: the most "
                        "that a layer in them may be thick (m), such as 250"
                    )
                n = max(1, int(np.ceil((depth[k + 1] - z) / thickest - 1e-9)))
            middle = (np.arange(n) + 0.5) / n
            top = z + (depth[k + 1] - z) * np.arange(n) / n
            between = {
                # (a quality factor may be infinite)
                c: a[c] + (b[c] - a[c]) * middle if np.isfinite(a[c] + b[c]) else np.inf
                for c in points
            }
            rows.append(pd.DataFrame({"depth_min": top, **between}))
        last = points[-1:].assign(depth_min=depth[-1])
        layers = pd.concat([*rows, last], ignore_index=True)
        same = (layers[[*points]] == layers[[*points]].shift()).all(axis=1)
        return LayeredModel(**layers[~same])


@dataclasses.dataclass(frozen=True, kw_only=True, eq=False)
class Body:
    """
    A region of one material in a `SectionModel`: a basin, a dyke, an intrusion.

    Parameters
    ----------
    x : array_like
        Where the corners of its outline are along the section (m), in order. The last
        is joined to the first. A curve has many corners.
    depth : array_like
        Their depths (m below sea level). They may be above the ground, as of a basin
        whose outline is closed there.
    vp : float
        P velocity (m/s).
    vs, density, qp, qs : float, optional
        S velocity (m/s), density (kg/m³) and quality factors, as in `LayeredModel()`.

    Raises
    ------
    ValueError
        For an outline of fewer than three corners, or a number that is none of a
        material.

    Examples
    --------
    ```python
    import seis

    basin = seis.Body(x=[100, 700, 400], depth=[0, 0, 250], vp=1800, vs=700)
    ```
    """

    x: Any
    depth: Any
    vp: float
    vs: float | None = None
    density: float | None = None
    qp: float | None = None
    qs: float | None = None

    def __post_init__(self):
        outline = _outline("", vars(self))
        numbers = {n: float(v) for n, v in _material(vars(self), (), "").items()}
        # (the arrays of a table are read-only)
        vars(self).update({c: outline[c].to_numpy() for c in outline}, **numbers)


def _corners(name: str, corners, least: int) -> pd.DataFrame:
    """The ``x`` and ``depth`` of the corners of a line or an outline, finite and at
    ``least`` so many."""
    at = {c: floats(np.atleast_1d(corners[c]), name + c) for c in ("x", "depth")}
    for c, values in at.items():
        each(name + c, values, np.isfinite(values), "must be finite")
    if not len(at["x"]) == len(at["depth"]) >= least:
        raise ValueError(
            f"{name}x and {name}depth: must be at least {least} corners and equally "
            f"many, got {len(at['x'])} and {len(at['depth'])}"
        )
    return pd.DataFrame(at)


def _outline(name: str, corners) -> pd.DataFrame:
    """The outline of a body or a cavity, whose last corner is joined to the first."""
    table = _corners(name, corners, 3)
    same = [table[c] == np.roll(table[c], 1) for c in table]
    rule = "two neighbouring corners must not be at one place"
    each(f"{name}x", table["x"], ~np.logical_and(*same), rule)
    return table


def _line(name: str, line) -> pd.DataFrame:
    """The top of a layer along a section: a table with ``x`` and ``depth``."""
    require_columns(line, ("x", "depth"), name, only=True)
    table = _corners(f"{name}.", line, 2)
    rising = np.append(True, np.diff(table["x"]) > 0)
    each(f"{name}.x", table["x"], rising, "must increase from row to row")
    return table


def holds(outline, x: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Whether places are inside an outline (its ``x`` and ``depth``): a line from each
    crosses it an odd number of times."""
    inside = np.zeros(np.shape(x), dtype=bool)
    ends = zip(np.roll(outline["x"], 1), np.roll(outline["depth"], 1), strict=True)
    for (xa, da), xb, db in zip(ends, outline["x"], outline["depth"], strict=True):
        if da != db:
            at = xa + (depth - da) * (xb - xa) / (db - da)
            inside ^= ((da > depth) != (db > depth)) & (x < at)
    return inside


class SectionModel(_Model):
    """
    Layers in a vertical section along a line, under a topography and with bodies.

    Parameters
    ----------
    layers : LayeredModel
        The layers, flat where no line below bends them.
    surface : pandas.DataFrame, optional
        The ground: a table with ``x`` (m along the line, increasing) and ``depth`` (m
        below sea level, so negative in a hill), straight between its rows. Without it
        the ground is the top of the first layer.
    interfaces : dict of int to pandas.DataFrame, optional
        Tables like ``surface`` for the tops of deeper layers, by the row of the layer:
        1 is the second.
    bodies : sequence of Body, default ()
        Regions of another material, with the same numbers as the layers. A later one
        lies over an earlier one.
    cavities : sequence of pandas.DataFrame, default ()
        Holes, such as a tunnel: the corners ``x`` and ``depth`` of the outline of each.
        They lie over the bodies.

    Raises
    ------
    TypeError
        If an argument is of another type.
    ValueError
        If two lines meet, a line or an outline has too few corners, or a body has
        other numbers than the layers. A layer that ends is a body.

    Examples
    --------
    ```python
    import pandas as pd
    import seis

    ground = seis.LayeredModel(depth_min=[0, 300], vp=[3000, 4500], vs=[1700, 2600])
    hill = pd.DataFrame({"x": [0, 800, 1200, 1600, 3000], "depth": [0, 0, -90, 0, 0]})
    basin = seis.Body(x=[100, 700, 400], depth=[0, 0, 250], vp=1800, vs=700)
    valley = seis.SectionModel(ground, surface=hill, bodies=[basin])
    valley.at(x=400, depth=100)["vp"]  # 1800.0
    ```
    """

    #: The lines by the row of the layer whose top they are, and the part of the
    #: section (m) that all of them cover.
    _lines: dict[int, pd.DataFrame]
    _ends: tuple[float, float]

    def __init__(
        self, layers, *, surface=None, interfaces=None, bodies=(), cavities=()
    ):
        bodies = tuple(bodies)
        if not isinstance(layers, LayeredModel):
            raise TypeError(
                f"layers: must be a seis.LayeredModel, got {type(layers).__name__}"
            )
        if not isinstance(interfaces, dict | None):
            raise TypeError(
                "interfaces: must be a dict of tables by the row of their layer, such "
                f"as {{1: table}}, got {type(interfaces).__name__}"
            )
        deeper = range(1, len(layers._args))
        if wrong := [k for k in interfaces or {} if k not in deeper]:
            raise ValueError(
                f"interfaces: must be of the rows of deeper layers, {[*deeper]}, got "
                f"{wrong[0]!r}"
            )
        lines = {} if surface is None else {0: _line("surface", surface)}
        for k, line in (interfaces or {}).items():
            lines[int(k)] = _line(f"interfaces[{k}]", line)
        for i, body in enumerate(bodies):
            if not isinstance(body, Body):
                raise TypeError(
                    f"bodies[{i}]: must be a seis.Body, got {type(body).__name__}"
                )
            has = [n for n in MATERIAL if getattr(body, n) is not None]
            if has != layers._numbers:
                raise ValueError(
                    f"bodies[{i}]: must have the numbers of the layers, "
                    f"{_listed(layers._numbers)}, got {_listed(has)}"
                )
        holes = []
        for i, hole in enumerate(cavities):
            require_columns(hole, ("x", "depth"), f"cavities[{i}]", only=True)
            holes.append(_outline(f"cavities[{i}].", hole))
        first = max((x["x"].iloc[0] for x in lines.values()), default=-np.inf)
        last = min((x["x"].iloc[-1] for x in lines.values()), default=np.inf)
        vars(self).update(
            _args={
                "layers": layers,
                "surface": lines.get(0),
                "interfaces": {k: line for k, line in lines.items() if k},
                "bodies": bodies,
                "cavities": tuple(holes),
            },
            _lines=lines,
            _ends=(float(first), float(last)),
        )
        self._check_lines()

    def _check_lines(self) -> None:
        """``ValueError`` where two lines meet, or no part of the section has all."""
        first, last = self._ends
        if first >= last:
            raise ValueError("surface and interfaces: must have a part of x in common")
        if not self._lines:
            return
        x = np.concatenate([line["x"] for line in self._lines.values()])
        x = np.unique(x.clip(first, last))
        thin = np.argwhere(np.diff(self._tops(x), axis=0) <= 0)
        if len(thin):
            k, i = thin[0]
            raise ValueError(
                f"interfaces: layer {k} must have some thickness everywhere, got none "
                f"at x = {x[i]:g} m; a layer that ends is one of the bodies"
            )

    def _tops(self, x: np.ndarray) -> np.ndarray:
        """The depths of the tops of all layers, a row for each, at the places ``x``."""
        tops = [np.full(np.shape(x), top) for top in self.layers._args["depth_min"]]
        for k, line in self._lines.items():
            tops[k] = np.interp(x, line["x"], line["depth"])
        return np.stack(tops)

    def __repr__(self) -> str:
        parts = ["layers", *(["surface"] if 0 in self._lines else [])]
        for name in ("interfaces", "bodies", "cavities"):
            if count := len(self._args[name]):
                parts.append(f"{name} ({count})")
        return f"SectionModel, {', '.join(parts)}:\n{self.layers._args}"

    @property
    def _numbers(self) -> list[str]:
        return self.layers._numbers

    def _values(self, name: str) -> np.ndarray:
        own = [getattr(body, name) for body in self.bodies]
        return np.append(self.layers._values(name), own)

    @property
    def layers(self) -> LayeredModel:
        """The layers, without the lines and the bodies."""
        return self._args["layers"]

    @property
    def surface(self) -> pd.DataFrame | None:
        """The ground, or None."""
        return copy.deepcopy(self._args["surface"])

    @property
    def interfaces(self) -> dict[int, pd.DataFrame]:
        """The tops of deeper layers that are not flat."""
        return copy.deepcopy(self._args["interfaces"])

    @property
    def bodies(self) -> tuple[Body, ...]:
        """The regions of another material."""
        return self._args["bodies"]

    @property
    def cavities(self) -> tuple[pd.DataFrame, ...]:
        """The outlines of the holes."""
        return copy.deepcopy(self._args["cavities"])

    def at(self, *, x, depth) -> dict[str, Any]:
        """
        Get the material at a place in the section.

        Parameters
        ----------
        x : float or array_like
            Where it is along the section (m).
        depth : float or array_like
            Depth (m below sea level). At a boundary the lower layer counts.

        Returns
        -------
        dict
            The numbers that the model has, by name: floats, or arrays of the shape of
            ``x`` and ``depth`` together.

        Raises
        ------
        ValueError
            For a place above the ground, in a cavity, or beyond the end of a line.
        """
        x, depth = _places(x=x, depth=depth)
        first, last = self._ends
        rule = f"must be from {first:g} to {last:g} m, where the lines are"
        each("x", x, (x >= first) & (x <= last), rule)
        tops = self._tops(x)
        each("depth", depth, depth >= tops[0], "must be below the ground")
        row = (depth >= tops).sum(axis=0) - 1
        numbers = {n: self.layers._values(n)[row] for n in self._numbers}
        for body in self.bodies:
            inside = holds(vars(body), x, depth)
            for n, v in numbers.items():
                numbers[n] = np.where(inside, getattr(body, n), v)
        for hole in self._args["cavities"]:
            each("depth", depth, ~holds(hole, x, depth), "must not be in a cavity")
        return _answer(numbers)


def _axes(**nodes) -> dict[str, Coord]:
    """The axes of a grid, evenly spaced metres. A coordinate says its step, also of
    one node."""
    axes = {}
    for name, values in nodes.items():
        step = None
        if isinstance(values, Coord):
            if values.units not in (None, "m"):
                raise ValueError(f"{name}: must be in m, got {values.units}")
            values, step = values.values, values.step
        x = floats(np.atleast_1d(values), name)
        if not (len(x) and np.all(np.isfinite(x))):
            raise ValueError(f"{name}: must be finite nodes (m), at least one")
        if step is None and len(x) == 1:
            raise ValueError(
                f"{name}: one node doesn't say how wide its cell is: give "
                f"seis.get_coord(start={x[0]:g}, step=..., shape=1)"
            )
        step = (x[-1] - x[0]) / (len(x) - 1) if step is None else float(step)
        if not (step > 0 and evenly_spaced(x, step)):
            raise ValueError(f"{name}: must increase in even steps")
        axes[name] = get_coord(start=float(x[0]), step=step, shape=len(x), units="m")
    return axes


class GridModel(_Model):
    """
    Cells on a grid, each of one material.

    A cell begins at its node: that of ``x[i]`` reaches to ``x[i + 1]``, and the last
    one as far again.

    Parameters
    ----------
    x, y : array_like or Coord
        The nodes (m), evenly spaced, east and north on the ``projection``.
    depth : array_like or Coord
        The nodes (m below sea level), evenly spaced and increasing. An axis of one node
        is a `seis.get_coord()`, which has a step.
    projection : seis.core.proj.Projection or str
        Where x and y are: a `~~seis.core.proj.Projection` or its text.
    vp : array_like or float
        P velocity (m/s), an array of ``(len(x), len(y), len(depth))`` or, as in all
        below, one number for all cells.
    vs, density, qp, qs : array_like or float, optional
        S velocity (m/s), density (kg/m³) and quality factors, as in `LayeredModel()`.

    Raises
    ------
    ValueError
        If the nodes are not evenly spaced, an array has another shape, or a number is
        none of a material, such as an S velocity above that of P, or one in km/s.

    Examples
    --------
    ```python
    import numpy as np
    import seis

    x = y = np.arange(-20e3, 20e3, 1000.0)
    depth = np.arange(0.0, 15e3, 1000.0)
    vp = 5000.0 + 0.1 * np.broadcast_to(depth, (len(x), len(y), len(depth)))
    frame = "AZIMUTHAL_EQUIDIST WGS-84 40.0 -120.0 0.0"
    block = seis.GridModel(x=x, y=y, depth=depth, projection=frame, vp=vp, vs=vp / 1.73)
    ```
    """

    def __init__(
        self, *, x, y, depth, projection, vp, vs=None, density=None, qp=None, qs=None
    ):
        given, axes = locals(), _axes(x=x, y=y, depth=depth)
        projection = as_projection(projection)
        if projection is None:
            raise ValueError("projection: must say where x and y are, got None")
        shape = tuple(axis.size for axis in axes.values())
        numbers = _material(given, shape, "cells")
        vars(self)["_args"] = {**axes, "projection": projection, **numbers}

    def __repr__(self) -> str:
        axes = {n: self._args[n] for n in DIMS_3D}
        rows = [f"GridModel, {' x '.join(str(a.size) for a in axes.values())} cells:"]
        rows += [f"{n:9}{a.min():g} to {a.max() + a.step:g} m" for n, a in axes.items()]
        for name in self._numbers:
            values, unit = self._values(name), MATERIAL[name][0] or ""
            rows.append(f"{name:9}{values.min():g} to {values.max():g} {unit}".rstrip())
        return "\n".join(rows)

    @property
    def patches(self) -> dict[str, Patch]:
        """The numbers that the model has, by name, as patches with the dims ``x``,
        ``y`` and ``depth``."""
        axes = [self._args[n] for n in DIMS_3D]
        vp = make_grid(
            self._args["vp"],
            origin=[axis.min() for axis in axes],
            grid_spacing=[axis.step for axis in axes],
            grid_type="VELOCITY_METERS",
            projection=self._args["projection"],
        )
        patches = {}
        for name in self._numbers:
            unit = MATERIAL[name][0]
            attrs = {**vp.attrs, "quantity": name, "data_units": unit}
            if name not in ("vp", "vs"):  # (NonLinLoc has no such grids)
                del attrs["grid_type"]
            patches[name] = Patch(self._args[name], vp.coords, vp.dims, attrs)
        return patches

    def at(self, *, x, y, depth) -> dict[str, Any]:
        """
        Get the material at a place in the grid.

        Parameters
        ----------
        x, y : float or array_like
            Where it is (m), east and north on the grid's projection.
        depth : float or array_like
            Depth (m below sea level). At a boundary the lower cell counts.

        Returns
        -------
        dict
            The numbers that the model has, by name: floats, or arrays of the shape of
            ``x``, ``y`` and ``depth`` together.

        Raises
        ------
        ValueError
            For a place outside of the grid.
        """
        cell = []
        places = _places(x=x, y=y, depth=depth)
        for name, place in zip(DIMS_3D, places, strict=True):
            nodes = self._args[name].values
            end = nodes[-1] + self._args[name].step
            rule = f"must be in the grid, from {nodes[0]:g} to {end:g} m"
            each(name, place, (place >= nodes[0]) & (place < end), rule)
            cell.append(np.searchsorted(nodes, place, side="right") - 1)
        return _answer({n: self._values(n)[tuple(cell)] for n in self._numbers})


# ------------------------------------------------- what a program is given

type Model = LayeredModel | GradientModel | SectionModel | GridModel
type ModelLike = Model | pd.DataFrame | str | os.PathLike

_KINDS: dict[type, str] = {
    LayeredModel: "layers",
    GradientModel: "gradients",
    SectionModel: "a section",
    GridModel: "a grid",
}


def to_model(velocity_model: ModelLike, *, vp_vs_ratio: float | None = None) -> Any:
    """
    A velocity model from any form that a user gives it in: a model, returned as it is;
    a table of layers, whose columns are the arguments of `LayeredModel`; or the path of
    a file, which `seis.io.read_velocity_model()` reads. ``TypeError`` for anything
    else. ``vp_vs_ratio`` gives a model without S velocities those of P over it.
    """
    if vp_vs_ratio is not None:
        model = to_model(velocity_model)
        if "vs" in model._numbers:
            raise ValueError("vp_vs_ratio: the model has S velocities (vs) of its own")
        return model.replace(
            vs=model._args["vp"] / positive("vp_vs_ratio", vp_vs_ratio)
        )
    if isinstance(velocity_model, _Model):
        return velocity_model
    if is_path(velocity_model):
        from seis.io import read_velocity_model  # (which imports this module)

        return read_velocity_model(velocity_model)
    if not isinstance(velocity_model, pd.DataFrame):
        raise TypeError(
            "velocity_model: must be a model, such as seis.LayeredModel(), a table of "
            f"layers or the path of a file, got {type(velocity_model).__name__}"
        )
    if "depth" in velocity_model and "depth_min" not in velocity_model:
        raise ValueError(
            "velocity_model: a table is of layers, with their tops in the column "
            "depth_min, got depth; for points with gradients between them give "
            "seis.GradientModel(**table)"
        )
    columns = ("depth_min", "vp")
    require_columns(velocity_model, columns, "velocity_model", MATERIAL, only=True)
    return LayeredModel(**velocity_model)


#: Whether a program takes a fluid: what it says of one, and the layers that must be
#: solid.
_FLUID = {
    "no": ("no fluid, and this model has one", slice(None)),
    "on top": ("a fluid only on top, and this model has one deeper", slice(1, None)),
    "not on top": ("no fluid on top, and this model has one", slice(1)),
    "yes": ("", slice(0)),
}


class _Takes(NamedTuple):
    """
    What a program can take: the kinds of models, the numbers it needs beside ``vp``,
    and whether there may be a fluid (`_FLUID`). ``ratio``: it has the option
    ``vp_vs_ratio``. ``shallow``: all layers may lie within 100 m of sea level, which in
    a program of earthquakes were meant in km, probably (REAL's go on to TauP, which
    says so). ``grid``: what to do with a grid instead.
    """

    kinds: tuple[type, ...]
    needs: tuple[str, ...]
    fluid: str
    ratio: bool = False
    shallow: bool = False
    grid: str = "give layers"


_LAYERS, _DEPTH = (LayeredModel,), (LayeredModel, GradientModel)
_WAVES = ("vs", "density", "qp", "qs")
_TIMES = "grids=seis.locate.nonlinloc.travel_time_grids(stations, model)"
_LOCATE = "locate with seis.locate.nonlinloc"

#: What each program can take, as `model_for()` checks it: a row for each.
PROGRAMS = {
    "Octo": _Takes(_LAYERS, ("vs",), "no"),
    "REAL": _Takes(_LAYERS, ("vs",), "no", shallow=True),
    "HypoDD": _Takes(
        _LAYERS, ("vs",), "no", grid=f"relocate with seis.locate.growclust and {_TIMES}"
    ),
    "invert_velocity_model": _Takes(_LAYERS, ("vs",), "no"),
    "Hypoinverse": _Takes(_LAYERS, ("vs",), "no", ratio=True, grid=_LOCATE),
    "GrowClust": _Takes(
        _DEPTH, ("vs",), "no", grid=f"give {_TIMES} and no velocity_model"
    ),
    "HASH": _Takes(
        _DEPTH, (), "yes", grid=f"{_LOCATE} and give HASH its catalog, without a model"
    ),
    # (it locates with P alone where there is no vs)
    "NonLinLoc": _Takes((*_DEPTH, GridModel), (), "no"),
    "TauP": _Takes(_DEPTH, ("vs",), "not on top"),
    "first_arrival": _Takes(_LAYERS, ("vs",), "no"),
    "fit_spectra": _Takes(_LAYERS, ("vs",), "no"),
    "make_synthetic": _Takes(_LAYERS, ("vs",), "no"),
    "seis.surface": _Takes(_LAYERS, ("vs", "density"), "on top", shallow=True),
    "hspec96": _Takes(_LAYERS, _WAVES, "no", shallow=True),
    "ISOLA": _Takes(_LAYERS, _WAVES, "no", shallow=True),
    "QSEIS": _Takes(_LAYERS, _WAVES, "yes", shallow=True),
    "SPECFEM2D": _Takes(
        (LayeredModel, SectionModel), ("vs", "density"), "yes", shallow=True
    ),
}


def _listed(names, last: str = "and") -> str:
    """Names as a sentence has them: ``vs, density and qp``."""
    *some, end = names
    return f"{', '.join(some)} {last} {end}" if some else end


def way_to_layers(velocity_model) -> str:
    """The way out where a user gave gradients, or the path of a file with them, which
    must be read first."""
    model = "seis.io.read_velocity_model(path)" if is_path(velocity_model) else "model"
    return f"give {model}.to_layers(step=250)"


def model_for(program: str, velocity_model, *, vp_vs_ratio=None) -> Any:
    """
    The ``velocity_model`` that a user gave to a ``program``, in any form that
    `to_model()` takes, as a model that the program can take (`PROGRAMS`).
    ``vp_vs_ratio`` is that option of a program that has it: the model gets its S
    velocities. What doesn't fit is a ``ValueError`` of one sentence with the way out.
    """
    takes, model = PROGRAMS[program], to_model(velocity_model)
    kind = type(model)
    if kind not in takes.kinds:
        way = {
            GradientModel: way_to_layers(velocity_model),
            SectionModel: "give model.layers",
        }.get(kind, takes.grid)
        raise ValueError(
            f"{program} takes {_listed([_KINDS[k] for k in takes.kinds], 'or')}, and "
            f"this is a {kind.__name__}: {way}"
        )
    model = to_model(model, vp_vs_ratio=vp_vs_ratio)
    if missing := [n for n in takes.needs if n not in model._numbers]:
        way = "add them" if len(missing) > 1 else "add it"
        if kind is SectionModel:
            way += " to its layers and bodies"
        if takes.ratio:
            way += ", or give vp_vs_ratio"
        raise ValueError(
            f"{program} needs {_listed(missing)}, which this model doesn't have: {way}"
        )
    says, solid = _FLUID[takes.fluid]
    if "vs" in model._numbers and (model._values("vs")[solid] == 0).any():
        way = "end it above the fluid"
        if kind is GridModel:
            way = "give those cells an S velocity"
        elif takes.fluid != "on top" and model._values("vs")[0] == 0:
            way = "begin it below the fluid"
        raise ValueError(f"{program} takes {says} (vs is 0): {way}")
    if isinstance(model, _Table) and not takes.shallow:
        name = model._args.columns[0]
        warn_km(model._args[name].to_numpy(), f"velocity_model.{name}")
    return model


def points(model: LayeredModel | GradientModel, top: float, bottom: float):
    """
    A model between two depths (m) as a table of points with straight lines between
    them, for a program that traces rays: two points at one depth are a boundary. The
    model is cut at ``top`` or reaches up to it, and goes on down to ``bottom``, which
    must be below its last layer or point.
    """
    table = model.to_frame()
    if bottom <= (last := max(top, table.iloc[-1, 0])):
        raise ValueError(f"bottom: must be below {last:g} m, got {bottom:g}")
    if isinstance(model, LayeredModel):
        # (at each top but the first the layer above it, and its own)
        tops = table.pop("depth_min").to_numpy()
        row = np.repeat(np.arange(len(tops)), 2)
        table = table.iloc[row[1:-1]].assign(depth=tops[row[2:]])
    inside = table[table["depth"] > top]
    ends = pd.DataFrame({"depth": [top, bottom], **model.at(depth=[top, bottom])})
    return pd.concat([ends[:1], inside, ends[1:]], ignore_index=True)


# ------------------------------------------------- the average of many rocks

# Brocher (2005), eq. 9 and eq. 1, in km/s and g/cm³
_VP_FROM_VS = np.polynomial.Polynomial([0.9409, 2.0947, -0.8206, 0.2683, -0.0251])
_DENSITY_FROM_VP = np.polynomial.Polynomial(
    [0.0, 1.6612, -0.4721, 0.0671, -0.0043, 0.000106]
)


def _relation(polynomial, values, name: str, low: float, high: float):
    """A relation of Brocher (2005), with a warning outside its range (m/s)."""
    values = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(f"{name}: must be finite and positive")
    if np.any((values < low) | (values > high)):
        what = f"{name} outside {low:g} to {high:g} m/s, the range of Brocher (2005)"
        _warn.warn(sw.RiskySettingWarning, what)
    return 1000.0 * polynomial(values / 1000.0)


@cite("brocher2005")
def vp_from_vs(vs):
    """
    The P velocity that rocks with an S velocity have on average.

    By Brocher (2005, eq. 9), for a first model where nothing better is known.
    Dry soil often has a lower one, soil below the water table a higher one:
    measure it.

    Parameters
    ----------
    vs : float or array_like
        S velocity in m/s, up to 4500. Above 5800 the P velocity falls.

    Returns
    -------
    numpy.ndarray or numpy.float64
        P velocity in m/s.

    Raises
    ------
    ValueError
        If a velocity is not finite and positive.

    Warns
    -----
    RiskySettingWarning
        If a velocity is above 4500 m/s.

    Examples
    --------
    ```python
    from seis.core import earth

    vp = earth.vp_from_vs([2500.0, 3500.0])
    density = earth.density_from_vp(vp)
    ```
    """
    return _relation(_VP_FROM_VS, vs, "vs", 0.0, 4500.0)


@cite("brocher2005")
def density_from_vp(vp):
    """
    The density that rocks with a P velocity have on average.

    By Brocher (2005, eq. 1). `vp_from_vs()` has an example.

    Parameters
    ----------
    vp : float or array_like
        P velocity in m/s, from 1500 to 8500.

    Returns
    -------
    numpy.ndarray or numpy.float64
        Density in kg/m³.

    Raises
    ------
    ValueError
        If a velocity is not finite and positive.

    Warns
    -----
    RiskySettingWarning
        If a velocity is outside 1500 to 8500 m/s.
    """
    return _relation(_DENSITY_FROM_VP, vp, "vp", 1500.0, 8500.0)
