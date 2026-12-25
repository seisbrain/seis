"""Pictures of catalogs: maps, depth sections and magnitudes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from seis._seis.catalog import B_VALUE_DEFAULTS
from seis.core import tables as T
from seis.core._warn import skip_events, warn
from seis.core.proj import Projection
from seis.core.select import preferred_magnitudes, usable_origins
from seis.core.stations import channel_table, first_channels
from seis.viz import _axes
from seis.warnings import EventSkippedWarning

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: What the colour bar of a column says; that of any other has its name.
_NAMES = {"depth": "Depth (km)", "magnitude": "Magnitude", "time": "Origin time (UTC)"}


def _warn_none(n: int) -> None:
    """One warning if there are no events: the axes stay empty."""
    if not n:
        warn(EventSkippedWarning, "events: there are none to draw")


def _places(catalog, require: tuple[str, ...]) -> pd.DataFrame:
    """The preferred origin of each event that has what is ``require``d, and its
    ``magnitude``."""
    tables = T.to_tables(catalog, read_picks=False)
    origins, usable, _ = usable_origins(tables, require=require)
    skip_events(f"without a {', '.join(require)}", origins["event_id"][~usable])
    origins["magnitude"] = preferred_magnitudes(tables).to_numpy()
    return origins[usable]


def _scatter(ax: Axes, x, y, origins: pd.DataFrame, color_by, label) -> None:
    """The events at ``x`` and ``y``, coloured by one of their columns or in the
    next colour of the axes."""
    _warn_none(len(x))
    n = len(ax.collections)
    look: dict[str, Any] = {"marker": _axes.MARKERS[n % len(_axes.MARKERS)]}
    # (smaller points where there are many)
    look |= {"s": min(16.0, max(2.0, 4000.0 / max(len(x), 1))), "label": label}
    if color_by is None:
        ax.scatter(x, y, color=f"C{n}", lw=0, **look)
        return
    columns = [c for c in origins if origins[c].dtype.kind in "iufM"]
    if color_by not in columns:
        raise ValueError(
            f"color_by: must be one of the columns {columns}, got {color_by!r}"
        )
    if ax.child_axes:
        raise ValueError("color_by: the axes have a colour bar already")
    values = origins[color_by]
    import matplotlib as mpl
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter, date2num

    dates: dict[str, Any] = {}
    if values.dtype.kind == "M":
        ticks = AutoDateLocator()
        dates = {"ticks": ticks, "format": ConciseDateFormatter(ticks)}
        values = np.where(values.isna(), np.nan, date2num(values))
    elif color_by == "depth":
        values = values / 1000.0
    # (events without a value are grey; the edge shows dark ones on dark paper)
    look["cmap"] = mpl.colormaps["cividis"].with_extremes(bad="0.6")
    look |= {"lw": 0.8, "edgecolors": ax.xaxis.label.get_color()}
    drawn = ax.scatter(x, y, c=values, plotnonfinite=True, **look)
    # (as high as the axes, whatever their shape)
    beside = ax.inset_axes((1.03, 0.0, 0.04, 1.0))
    name = _NAMES.get(color_by, color_by)
    ax.figure.colorbar(drawn, cax=beside, label=name, **dates)


def map_events(
    catalog,
    *,
    stations=None,
    center: tuple[float, float] | None = None,
    color_by: str | None = None,
    label: str | None = None,
    ax: Axes | None = None,
    show: bool = False,
) -> Axes:
    """
    Draw a map of earthquakes, and of stations.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Any catalog, or a table with ``latitude`` and ``longitude`` (degrees). An event
        is at its preferred origin, else its last; one without a place is left out with
        a warning.
    stations : path, Inventory or pandas.DataFrame, optional
        Stations to draw as triangles.
    center : tuple of float, optional
        A latitude and longitude (degrees). The axes are then the distances east and
        north of it (km). Without it they are degrees.
    color_by : str, optional
        The column that colours the events: ``"depth"`` (in km), ``"time"``,
        ``"magnitude"``, or another of the table ``origins`` that has numbers, such as
        ``"cluster"``. Events without a value are grey. Of a table of your own only the
        columns that event tables have are kept.
    label : str, optional
        The name of these events in the legend.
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
    from seis import examples, viz

    ex = examples.load()
    ax = viz.map_events(ex.catalog, stations=ex.inventory, color_by="depth")
    ax.set_title("Example events")
    ```

    More in the [guide](../user-guide/viz.qmd#map).
    """
    origins = _places(catalog, ("latitude", "longitude"))
    placed = None if stations is None else first_channels(channel_table(stations))
    ax = _axes.begin(ax)
    drawn = [origins] if placed is None else [origins, placed]
    if center is None:
        x = [table["longitude"].to_numpy() for table in drawn]
        y = [table["latitude"].to_numpy() for table in drawn]
        if len(every := np.concatenate(x)) and np.ptp(every) > 180:
            x = [east % 360 for east in x]  # (the map lies across 180 degrees)
        ax.set(xlabel="Longitude (°)", ylabel="Latitude (°)")
        aspect = 1.0 / np.cos(np.radians(y[0].mean())) if len(origins) else 1.0
    else:
        around = Projection.from_proj("aeqd", "WGS84", *center)
        xy = [around.to_xy(table["latitude"], table["longitude"]) for table in drawn]
        x, y = ([one[k] / 1000.0 for one in xy] for k in (0, 1))
        ax.set(xlabel="East (km)", ylabel="North (km)")
        aspect = 1.0
    _scatter(ax, x[0], y[0], origins, color_by, label)
    if placed is not None:
        ink = ax.xaxis.label.get_color()
        ax.plot(x[1], y[1], "^", mfc="none", mec=ink, zorder=0.9)
    ax.set_aspect(aspect, adjustable="datalim")
    ax.ticklabel_format(useOffset=False)
    ax.locator_params(nbins=6)
    # (the limits grow with the first layout, and the labels are to have their room)
    ax.figure.canvas.figure.draw_without_rendering()
    return _axes.end(ax, show)


def section(
    catalog,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    distance_max: float = np.inf,
    color_by: str | None = None,
    label: str | None = None,
    units: _axes.Units = "km",
    ax: Axes | None = None,
    show: bool = False,
) -> Axes:
    """
    Draw the depths of earthquakes along a line on the map.

    The events between the two ends of the line are drawn, at the distance from its
    start to the point of the line that is closest to them. Depth and distance have one
    scale: `ax.set_aspect("auto")` stretches a flat section. Distances are measured on a
    flat map around ``start``: over thousands of km they are some per cent off.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Any catalog, or a table with ``latitude`` and ``longitude`` (degrees) and
        ``depth`` (m). An event is at its preferred origin, else its last; one without a
        place or a depth is left out with a warning.
    start, end : tuple of float
        The latitude and longitude (degrees) of the ends of the line.
    distance_max : float, default inf
        Draw only the events up to this distance from the line (m).
    color_by : str, optional
        The column that colours the events, as for `map_events()`.
    label : str, optional
        The name of these events in the legend.
    units : str, default "km"
        The unit of both axes, ``"km"`` or ``"m"``.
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
    from seis import examples, viz

    ex = examples.load()
    line = (40.0, -120.2), (40.0, -119.8)
    ax = viz.section(ex.catalog, *line, distance_max=5000.0)
    ```

    More in the [guide](../user-guide/viz.qmd#section).
    """
    unit = _axes.metres(units)
    around = Projection.from_proj("aeqd", "WGS84", *start)
    line = np.array(around.to_xy(*end))
    length = float(np.hypot(*line))
    if not length:
        raise ValueError(f"end: must be another place than start, got {end}")
    origins = _places(catalog, ("latitude", "longitude", "depth"))
    x, y = around.to_xy(origins["latitude"], origins["longitude"])
    along = x * line[0] + y * line[1]
    aside = np.abs(x * line[1] - y * line[0]) / length
    # (compared before the division, whose rounding could lose an event at the end)
    near = (along >= 0) & (along <= line[0] * line[0] + line[1] * line[1])
    near &= aside <= distance_max
    ax = _axes.begin(ax)
    depth = origins["depth"].to_numpy() / unit
    _scatter(
        ax, along[near] / length / unit, depth[near], origins[near], color_by, label
    )
    # (from sea level down, so that the depth can be seen)
    ax.update_datalim([(0.0, 0.0)], updatex=False)
    ax.autoscale_view(scalex=False)
    ax.yaxis.set_inverted(True)
    ax.set(xlim=(0.0, length / unit), aspect="equal")
    ax.set(xlabel=f"Distance along the section ({units})", ylabel=f"Depth ({units})")
    return _axes.end(ax, show)


def magnitude_frequency(
    catalog,
    fit: dict | None = None,
    *,
    label: str | None = None,
    ax: Axes | None = None,
    show: bool = False,
) -> Axes:
    """
    Draw how many events have a magnitude or a larger one, and the
    Gutenberg-Richter law that fits them.

    The magnitudes are counted in the bins of ``fit``, else in bins of 0.1, whose
    centres are its multiples.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Any catalog, or a table of events. An event counts with its preferred magnitude,
        else its last; one without is left out with a warning.
    fit : dict, optional
        The result of `seis.catalog.b_value()`, drawn as a line from its completeness
        magnitude on.
    label : str, optional
        The name of the events in the legend.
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
    import numpy as np
    import pandas as pd

    from seis import catalog, viz

    magnitudes = 0.95 + np.random.default_rng(0).exponential(0.434, 5000)
    events = pd.DataFrame({"magnitude": magnitudes})
    ax = viz.magnitude_frequency(events, catalog.b_value(events, 1.2))
    ```

    More in the [guide](../user-guide/viz.qmd#magnitudes).
    """
    width = (fit or B_VALUE_DEFAULTS)["magnitude_bin"]
    magnitudes = preferred_magnitudes(T.to_tables(catalog, read_picks=False))
    skip_events("without a magnitude", magnitudes.index[magnitudes.isna()])
    values = magnitudes.dropna().to_numpy()
    if width:  # (the bins of `seis.catalog`: one between two centres is of the upper)
        values = np.floor(values / width + 0.5 + 1e-4) * width
    _warn_none(len(values))
    centre, count = np.unique(values, return_counts=True)
    larger = count[::-1].cumsum()[::-1]
    ax = _axes.begin(ax)
    n = len(ax.lines)
    marker = _axes.MARKERS[n % len(_axes.MARKERS)]
    ax.plot(centre, larger, marker, ms=4, color=f"C{n}", label=label)
    if fit is not None and len(centre):
        ends = np.array([fit["completeness_magnitude"], centre[-1]])
        law = 10 ** (fit["a_value"] - fit["b_value"] * (ends - width / 2))
        slope = f"b = {fit['b_value']:.2f} ± {fit['b_value_uncertainty']:.2f}"
        # (beside points of its colour a line is easy to miss)
        ink, line = ax.xaxis.label.get_color(), _axes.LINES[n % len(_axes.LINES)]
        ax.plot(ends, law, line, lw=1.2, color=ink, label=slope)
    ax.set_yscale("log")
    ax.set(xlabel="Magnitude", ylabel="Events of this magnitude or larger")
    return _axes.end(ax, show, inside=True)
