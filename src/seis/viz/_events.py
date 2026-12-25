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


def _point(name: str, value) -> tuple[float, float]:
    """A place as latitude and longitude (degrees)."""
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all() or abs(point[0]) > 90:
        raise ValueError(
            f"{name}: must be (latitude, longitude) in degrees, got {value}"
        )
    return float(point[0]), float(point[1])


def _around(point: tuple[float, float]) -> Projection:
    """East and north (m) of ``point``, with true distances and azimuths from it."""
    return Projection.from_proj("aeqd", "WGS84", *point)


def _warn_none(n: int) -> None:
    """One warning if there are no events: the axes stay empty."""
    if not n:
        warn(EventSkippedWarning, "events: there are none to draw")


def _places(events, require: tuple[str, ...]) -> pd.DataFrame:
    """The preferred origin of each event that has what is ``require``d, and its
    ``magnitude``."""
    tables = T.to_tables(events, read_picks=False)
    origins, usable, _ = usable_origins(tables, require=require)
    _warn_none(len(origins))
    skip_events(f"without a {', '.join(require)}", origins["event_id"][~usable])
    origins["magnitude"] = preferred_magnitudes(tables).to_numpy()
    return origins[usable]


def _check_color(ax: Axes | None, origins: pd.DataFrame, color_by) -> None:
    """Refuse a ``color_by`` that is not a column with numbers or times, or another
    than that of the events on the axes: a colour would then say two things."""
    if color_by is None:
        return
    columns = [c for c in origins if origins[c].dtype.kind in "iufM"]
    if color_by not in columns:
        raise ValueError(
            f"color_by: must be one of the columns {columns}, got {color_by!r}"
        )
    ids = [str(one.get_gid()) for one in ax.child_axes] if ax else []
    there = [i.removeprefix("seis-bar-") for i in ids if i.startswith("seis-bar-")]
    if there and there != [color_by]:
        raise ValueError(
            f"color_by: the colours of the axes are of {there[0]!r}, got {color_by!r}"
        )


def _scatter(ax: Axes, x, y, origins: pd.DataFrame, color_by, label) -> None:
    """The events at ``x`` and ``y``, coloured by one of their columns or in the
    next colour of the axes."""
    n = _axes.number(ax, "events")
    # (smaller points where there are many)
    size = min(16.0, max(2.0, 4000.0 / max(len(origins), 1)))
    look: dict[str, Any] = {"s": size, "lw": 0, "label": label}
    look["marker"] = _axes.MARKERS[n % len(_axes.MARKERS)]
    if color_by is None:
        _axes.mark(ax, ax.scatter(x, y, color=f"C{n}", **look), "events")
        return
    import matplotlib as mpl

    values = origins[color_by]
    if values.dtype.kind == "f":
        values = values.where(np.isfinite(values))
    if not values.notna().any():  # (nor has a colour bar anything to say)
        _axes.mark(ax, ax.scatter(x, y, color="0.6", **look), "events")
        return
    dates = {}
    if values.dtype.kind == "M":
        from matplotlib.dates import date2num

        dates = dict(zip(("ticks", "format"), _axes.dates(), strict=True))
        values = pd.Series(date2num(values)).where(values.notna().to_numpy())
    elif color_by == "depth":
        values = values / 1000.0
    # (an event without a value is grey, not left out)
    colors = mpl.colormaps["cividis"].with_extremes(bad="0.6")
    # (an edge, as the darkest colour is not seen on dark paper)
    look |= {"lw": 0.8, "edgecolors": _axes.ink(ax)}
    # (the events of all calls have one scale, and one bar)
    there: list[Any] = [
        c
        for c in ax.collections
        if str(c.get_gid()).startswith("seis-events-") and c.get_array() is not None
    ]
    scale = there[0].norm if there else None
    drawn: Any = ax.scatter(
        x, y, c=values, cmap=colors, norm=scale, plotnonfinite=True, **look
    )
    every = [np.ma.filled(c.get_array(), np.nan) for c in (drawn, *there)]
    drawn.set_clim(np.nanmin(np.concatenate(every)), np.nanmax(np.concatenate(every)))
    _axes.mark(ax, drawn, "events")
    if not there:
        _axes.bar(ax, drawn, color_by, _NAMES.get(color_by, color_by), **dates)


def _middle(tables: list[pd.DataFrame]) -> float | None:
    """The longitude that those of a map lie around, within 180 degrees of it, so
    that they go on past 180 where the map lies across it; None without a place."""
    east = np.concatenate([table["longitude"] for table in tables])
    if len(east) and np.ptp(east) > 180:
        east = east % 360
        if np.ptp(east) > 180:  # (all around the world)
            return 180.0
    return float(np.mean(east)) if len(east) else None


def map_events(
    events,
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
    events : path, Catalog, Event, EventTables or pandas.DataFrame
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
        Where to draw; without it, a new figure. Each call on the same axes takes the
        next colour and marker.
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
    origins = _places(events, ("latitude", "longitude"))
    placed = None if stations is None else first_channels(channel_table(stations))
    _check_color(ax, origins, color_by)
    holds = "a map in degrees"
    if center is None:
        # (the first call with a place decides it for the axes)
        known = vars(ax).get("_seis_middle") if ax and _axes.number(ax, "") else None
        if known is None:
            known = _middle([t for t in (origins, placed) if t is not None])
        around_east = known or 0.0

        def where(rows):
            x = (rows["longitude"].to_numpy() - around_east + 180) % 360 - 180
            return x + around_east, rows["latitude"].to_numpy()

        names = {"xlabel": "Longitude (°)", "ylabel": "Latitude (°)"}
        middle = origins["latitude"].mean() if len(origins) else 0.0
        aspect = 1.0 / np.cos(np.radians(middle))
    else:
        around = _around(point := _point("center", center))
        holds = f"a map around {point}"

        def where(rows):
            xy = around.to_xy(rows["latitude"].to_numpy(), rows["longitude"].to_numpy())
            return xy[0] / 1000.0, xy[1] / 1000.0

        names = {"xlabel": "East (km)", "ylabel": "North (km)"}
        aspect = 1.0
    ax = _axes.begin(ax, holds)
    if center is None:
        vars(ax)["_seis_middle"] = known
    _scatter(ax, *where(origins), origins, color_by, label)
    if placed is not None:
        ax.plot(*where(placed), "^", mfc="none", mec=_axes.ink(ax), zorder=0.9)
    if ax.get_aspect() == "auto":
        ax.set_aspect(aspect)
    if len(origins):  # (events on one line are on a map too, not on a strip)
        (west, south), (east, north) = ax.dataLim.get_points()
        half = max(east - west, aspect * (north - south)) / 4
        x, y = (west + east) / 2, (south + north) / 2
        corners = [(x + s * half, y + s * half / aspect) for s in (-1, 1)]
        ax.update_datalim(corners)
        ax.autoscale_view()
    ax.ticklabel_format(useOffset=False)
    ax.locator_params(nbins=6)
    ax.set(**names)
    return _axes.end(ax, show)


def section(
    events,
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
    events : path, Catalog, Event, EventTables or pandas.DataFrame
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
        Where to draw; without it, a new figure. Each call on the same axes takes the
        next colour and marker.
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
    ends = _point("start", start), _point("end", end)
    around = _around(ends[0])
    line = np.array(around.to_xy(*ends[1]))
    if not (length := float(np.hypot(*line))):
        raise ValueError(f"end: must be another place than start, got {end}")
    if not distance_max > 0:
        raise ValueError(f"distance_max: must be positive, got {distance_max}")
    origins = _places(events, ("latitude", "longitude", "depth"))
    x, y = around.to_xy(origins["latitude"].to_numpy(), origins["longitude"].to_numpy())
    along = (x * line[0] + y * line[1]) / length
    # (an event at an end is on the section, whatever the rounding)
    near = (along >= -1e-9 * length) & (along <= (1 + 1e-9) * length)
    near &= np.abs(x * line[1] - y * line[0]) / length <= distance_max
    if len(origins) and not near.any():
        _warn_none(0)
    _check_color(ax, origins, color_by)
    ax = _axes.begin(ax, f"a section from {ends[0]} to {ends[1]} in {units}")
    depth = origins["depth"].to_numpy()[near] / unit
    _scatter(ax, along[near] / unit, depth, origins[near], color_by, label)
    # (from sea level down, so that the depth can be seen, and not a strip)
    ax.update_datalim([(0.0, 0.0), (0.0, length / unit / 10)], updatex=False)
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
        Where to draw; without it, a new figure. Each call on the same axes takes the
        next colour, marker and line style.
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
    width = B_VALUE_DEFAULTS["magnitude_bin"]
    if fit is not None:
        needs = ("a_value", "b_value", "b_value_uncertainty")
        needs += ("completeness_magnitude", "magnitude_bin")
        if missing := [name for name in needs if name not in fit]:
            raise ValueError(
                f"fit: must be the result of catalog.b_value(), got no {missing[0]}"
            )
        width = fit["magnitude_bin"]
    magnitudes = preferred_magnitudes(T.to_tables(catalog, read_picks=False))
    _warn_none(len(magnitudes))
    known = magnitudes.notna().to_numpy()
    skip_events("without a magnitude", magnitudes.index[~known])
    values = magnitudes.to_numpy()[known]
    if width:  # (the bins of `seis.catalog`: one between two centres is of the upper)
        values = np.floor(values / width + 0.5 + 1e-4) * width
    centre, count = np.unique(values, return_counts=True)
    larger = count[::-1].cumsum()[::-1]
    ax = _axes.begin(ax, "numbers of events against magnitude")
    n = _axes.number(ax, "magnitudes")
    marker = _axes.MARKERS[n % len(_axes.MARKERS)]
    (drawn,) = ax.plot(centre, larger, marker, ms=4, color=f"C{n}", label=label)
    _axes.mark(ax, drawn, "magnitudes")
    if fit is not None and len(centre):
        ends = np.array([fit["completeness_magnitude"], centre[-1]])
        law = 10 ** (fit["a_value"] - fit["b_value"] * (ends - width / 2))
        slope = f"b = {fit['b_value']:.2f} ± {fit['b_value_uncertainty']:.2f}"
        # (beside points of its colour a line is easy to miss)
        look: dict[str, Any] = {
            "color": _axes.ink(ax),
            "ls": _axes.LINES[n % len(_axes.LINES)],
        }
        ax.plot(ends, law, lw=1.2, label=slope, **look)
    ax.set_yscale("log")
    ax.set(xlabel="Magnitude", ylabel="Events of this magnitude or larger")
    return _axes.end(ax, show, inside=True)
