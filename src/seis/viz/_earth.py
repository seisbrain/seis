"""Pictures of earth models."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from seis.core.earth import (
    GridModel,
    LayeredModel,
    ModelLike,
    SectionModel,
    holds,
    points,
    to_model,
)
from seis.viz import _axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def velocity_model(
    velocity_model: ModelLike,
    *,
    label: str | None = None,
    units: _axes.Units = "km",
    ax: Axes | None = None,
    show: bool = False,
) -> Axes:
    """
    Draw an earth model of any kind.

    Layers and gradients are lines of the P and the S velocity against depth. A section
    is an image of its P velocity, and so is a grid, cut along x through its middle. The
    last layer has no end: the picture stops a quarter deeper than its top.

    Parameters
    ----------
    velocity_model : LayeredModel, GradientModel, SectionModel, GridModel, \
pandas.DataFrame or path
        The [earth model](../user-guide/earth_models.qmd): a model, a table of layers
        or a file.
    label : str, optional
        The name of layers or gradients in the legend, before the wave. An image has
        none.
    units : str, default "km"
        ``"km"`` for km and km/s or ``"m"`` for m and m/s.
    ax : matplotlib.axes.Axes, optional
        Where to draw; without it, a new figure.
    show : bool, default False
        Show the figure on the screen.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, for what you want to add or change.

    Examples
    --------
    ```python
    import seis
    from seis import viz

    crust = seis.LayeredModel(depth_min=[0, 4000, 15000], vp=[5000, 6000, 6600])
    ax = viz.velocity_model(crust)
    ```

    More in the [guide](../user-guide/viz.qmd#velocity-model).
    """
    model, unit = to_model(velocity_model), _axes.metres(units)
    if isinstance(model, SectionModel | GridModel):
        if label is not None:
            raise ValueError("label: is for lines; an image has no entry in the legend")
        ax = _axes.begin(ax)
        _draw_image(ax, model, unit, units)
    else:
        ax = _axes.begin(ax)
        _draw_lines(ax, model, label, unit)
        ax.set_xlabel(f"Velocity ({units}/s)")
    ax.yaxis.set_inverted(True)
    ax.set_ylabel(f"Depth ({units})")
    return _axes.end(ax, show)


def _more(first: float, last: float) -> float:
    """How much further to draw what has no end."""
    return 0.25 * (last - first) or 1000.0


def _draw_lines(ax: Axes, model, label, unit) -> None:
    """The velocities against depth: a colour for each wave and a line style for each
    model."""
    table = model.to_frame()
    if isinstance(model, LayeredModel) or len(table) == 1:
        top, last = table.iloc[[0, -1], 0]
        table = points(model, top, last + _more(top, last))
    n = sum(line.get_color() == "C0" for line in ax.lines)
    line, depth = _axes.LINES[n % len(_axes.LINES)], table["depth"] / unit
    for name, wave, color in (("vp", "P", "C0"), ("vs", "S", "C1")):
        if name in table:
            text = wave if label is None else f"{label}, {wave}"
            ax.plot(table[name] / unit, depth, line, color=color, label=text)


def _draw_image(ax: Axes, model: SectionModel | GridModel, unit, units) -> None:
    """The P velocity in a section, or in the middle row of a grid."""
    if ax.child_axes:
        raise ValueError("ax: the axes have a colour bar already")
    if isinstance(model, SectionModel):
        values, ends = _in_section(model)
        along = f"Distance along the section ({units})"
    else:
        vp = model.patches["vp"]
        x, y, z = (vp.get_coord(name) for name in vp.dims)
        row = len(y) // 2
        values = vp.data[:, row].T
        ends = x.min(), x.max() + x.step, z.max() + z.step, z.min()
        along = f"x ({units}), at y = {y.values[row] / unit:g} {units}"
    left, right, bottom, top = (end / unit for end in ends)
    extent = (left, right, bottom, top)
    drawn = ax.imshow(values / unit, "cividis", extent=extent, aspect="auto")
    _axes.color_bar(ax, drawn, f"P velocity ({units}/s)")
    ax.set_xlabel(along)


def _in_section(model: SectionModel):
    """The P velocity at 500 depths and 1000 places along a section, NaN above the
    ground and in the cavities, and the ends: left, right, bottom and top."""
    parts = [*map(vars, model.bodies), *model.cavities]
    x = [part["x"] for part in (*model._lines.values(), *parts)]
    x = np.concatenate(x or [[0.0, 1000.0]])
    room = _more(x.min(), x.max())
    # (to the ends of the lines, if there are any)
    x = np.linspace(*np.clip([x.min() - room, x.max() + room], *model._ends), 1000)
    tops = model._tops(x)
    top, last = tops[0].min(), max([tops[-1].max(), *(max(p["depth"]) for p in parts)])
    bottom = last + _more(top, last)
    ends = x[0], x[-1], bottom, top
    x, depth = np.meshgrid(x, np.linspace(top, bottom, 500))
    ground = depth >= tops[0]
    for hole in model.cavities:
        ground &= ~holds(hole, x, depth)
    vp = np.full(x.shape, np.nan)
    vp[ground] = model.at(x=x[ground], depth=depth[ground])["vp"]
    return vp, ends
