"""Pictures of sources: mechanisms and stresses on a stereonet, and spectra."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from seis._seis import common
from seis.core import select
from seis.core import tables as T
from seis.core._checks import require_columns
from seis.core._mechanism import mechanisms
from seis.core._warn import if_none
from seis.source.core import _SPECTRUM_CODES, source_spectrum
from seis.viz import _axes
from seis.warnings import MissingWaveformWarning

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from seis import Patch

# ---------------------------------------------------------------- stereonet


def _direction(azimuth, plunge) -> np.ndarray:
    """The unit vectors (north, east, down) of directions (degrees)."""
    a, p = (np.radians(np.asarray(x, np.float64)) for x in (azimuth, plunge))
    return np.array([np.cos(p) * np.cos(a), np.cos(p) * np.sin(a), np.sin(p)])


def _project(vectors: np.ndarray) -> np.ndarray:
    """Where unit vectors (north, east, down), or their opposites if they point up,
    pierce the lower hemisphere, seen from above in equal area: x and y."""
    north, east, down = vectors
    scale = np.where(down < 0, -1, 1) / np.sqrt(1 + np.abs(down))
    return np.array([scale * east, scale * north])


def _plane(strike: float, dip: float) -> np.ndarray:
    """The curve of a plane, with a gap at its end."""
    turn = np.radians(np.linspace(0, 180, 181))
    along, down = _direction(strike, 0), _direction(strike + 90, dip)
    curve = np.outer(along, np.cos(turn)) + np.outer(down, np.sin(turn).clip(0))
    return np.hstack([_project(curve), [[np.nan], [np.nan]]])


def _cone(azimuth: float, plunge: float, angle: float) -> np.ndarray:
    """The curve of the directions at an ``angle`` (degrees) from an axis."""
    turn, a = np.radians(np.linspace(0, 360, 361)), np.radians(angle)
    axis = _direction(azimuth, plunge)
    level, steep = _direction(azimuth + 90, 0), _direction(azimuth, plunge + 90)
    circle = np.outer(level, np.cos(turn)) + np.outer(steep, np.sin(turn))
    cone = np.cos(a) * axis[:, None] + np.sin(a) * circle
    curve = _project(cone)
    # (no line across the net where the cone goes on at the opposite edge)
    curve[:, 1:][:, np.diff(cone[2] < 0)] = np.nan
    return curve


def _draw_polarities(ax: Axes, tables) -> None:
    """The first motions of the P picks, where their rays leave the source."""
    picks = select.phase_picks(tables, ("P",), arrivals=False)
    rays = select._reference_arrivals(tables)
    origin = select.preferred_mechanisms(tables)["triggering_origin_id"]
    if (origin != "").any():  # (rays of another one would be in the wrong place)
        rays = tables.arrivals[tables.arrivals["origin_id"].isin(origin)]
    rays = rays.merge(
        picks[["resource_id", "polarity"]], left_on="pick_id", right_on="resource_id"
    )
    azimuth = rays["takeoff_azimuth"].fillna(rays["azimuth"])  # (the ray's, if given)
    x, y = _project(_direction(azimuth, 90 - rays["takeoff_angle"]))
    motion = select.polarity_codes(rays["polarity"])
    ink = ax.xaxis.label.get_color()
    for sign, name, fill in ((1, "up", ink), (-1, "down", "none")):
        at = (motion == sign) & np.isfinite(x)
        if at.any():
            ax.scatter(x[at], y[at], s=25, fc=fill, ec=ink, label=name, zorder=3)


def _draw_stress(ax: Axes, stress: dict) -> None:
    """The principal stresses in their cones."""
    for k, name in enumerate(("s1", "s2", "s3")):
        color, marker = f"C{k}", _axes.MARKERS[k]
        axis = stress[f"{name}_azimuth"], stress[f"{name}_plunge"]
        ax.plot(*_project(_direction(*axis)), marker, color=color, label=name.upper())
        cone = _cone(*axis, stress[f"{name}_uncertainty"])
        ax.plot(*cone, _axes.LINES[k], lw=1, color=color)


def stereonet(
    result,
    *,
    event_id: str | None = None,
    polarities: bool = True,
    label: str | None = None,
    ax: Axes | None = None,
    show: bool = False,
) -> Axes:
    """
    Focal mechanisms, planes or principal stresses on a stereonet: the lower
    hemisphere in equal area, seen from above with north up.

    Of a mechanism it has both nodal planes, and the letters P and T at its axes. Of
    one event it also has the first motions of the P picks, full for up and open for
    down, where the arrival of the pick has the azimuth and the takeoff angle of its
    ray, as in the result of `seis.source.hash.focal_mechanisms()`. The arrivals are
    those of the origin that the mechanism names or, if it names none, of the
    preferred one.

    Parameters
    ----------
    result : path, Catalog, Event, EventTables, pandas.DataFrame or dict
        Events with focal mechanisms (each counts with its preferred, else first,
        one); a table of planes with ``strike`` and ``dip`` (degrees), such as the
        ``planes`` of `seis.catalog.fault_planes()`; or the ``stress`` of
        `seis.source.satsi.stress_tensor()`, drawn as its three axes in their cones
        of uncertainty.
    event_id : str, optional
        The event of the catalog to draw; without it, all.
    polarities : bool, default True
        Whether to draw the first motions of a single event.
    label : str, optional
        The name of the planes in the legend.
    ax : matplotlib.axes.Axes, optional
        Where to draw; without it, a new figure.
    show : bool, default False
        Show the figure on the screen.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, for what you want to add or change. The net is the circle of
        radius 1 around (0, 0).

    Examples
    --------
    ```python
    import seis.source.hash as hash
    from seis import viz

    mechanisms = hash.focal_mechanisms(catalog, inventory, model)
    ax = viz.stereonet(mechanisms, event_id=event_id)
    ```

    More in the [guide](../user-guide/viz.qmd#stereonet).
    """
    of_stress = isinstance(result, dict) and "s1_azimuth" in result
    of_planes = isinstance(result, pd.DataFrame) and "strike" in result
    if event_id is not None and (of_stress or of_planes):
        raise ValueError("event_id: is for the events of a catalog")
    if label is not None and of_stress:
        raise ValueError("label: is for planes; the axes of a stress have their names")
    tables = axes = None
    if of_planes:
        require_columns(result, ("strike", "dip"), "planes")
        if_none(result, "planes: there are none")
        planes = result[["strike", "dip"]].to_numpy(np.float64)
    elif not of_stress:
        tables = T.to_tables(result)
        tables = tables if event_id is None else tables.select(event_id)
        if_none(tables.events, "events: there are none to draw")
        found = mechanisms(tables)
        given = [found[c].to_numpy(np.float64) for c in ("strike", "dip", "rake")]
        other = common.auxiliary_plane(*given)
        planes = np.vstack([np.transpose(given[:2]), np.transpose(other[:2])])
        axes = common.principal_axes(*given)
    ax = _axes.begin(ax)
    ink = ax.xaxis.label.get_color()
    n = len({line.get_color() for line in ax.lines})
    ax.add_patch(_axes.import_pyplot().Circle((0, 0), 1, fill=False, ec=ink))
    ax.text(0, 1.03, "N", ha="center", color=ink)
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.15), aspect="equal")
    ax.axis("off")
    if of_stress:
        _draw_stress(ax, result)
        return _axes.end(ax, show)
    look: dict[str, Any] = {"color": f"C{n}", "ls": _axes.LINES[n % len(_axes.LINES)]}
    curves = [np.empty((2, 0)), *(_plane(strike, dip) for strike, dip in planes)]
    ax.plot(*np.hstack(curves), lw=1, label=label, **look)
    if axes is not None:
        for name, column in (("T", 0), ("P", 2)):
            x, y = _project(_direction(axes[:, column], axes[:, column + 1]))
            letter: dict[str, Any] = {"marker": f"${name}$", "ls": "none", "ms": 8}
            ax.plot(x, y, color=f"C{n}", **letter)
    if tables is not None and polarities and len(tables.events) == 1:
        _draw_polarities(ax, tables)
    return _axes.end(ax, show)


# ------------------------------------------------------------------ spectra


def spectra(
    spectra: Patch,
    fits: pd.DataFrame | None = None,
    *,
    ax: Axes | None = None,
    show: bool = False,
) -> Axes:
    """
    Displacement spectra of earthquakes, with their noise (dotted) and the fitted
    ones (dashed).

    Parameters
    ----------
    spectra : Patch
        Of `seis.source.spectra()`. It draws the combined spectrum of each instrument,
        in one colour for each event. Select those of an event or a station before.
    fits : pandas.DataFrame, optional
        The table of `seis.source.fit_spectra()`. The fits of other spectra are not
        drawn.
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
    from seis import examples, source, viz

    data = examples.make_source(n_events=1, n_stations=4)
    spec = source.spectra(data.catalog, data.waveforms)
    fits = source.fit_spectra(data.catalog, data.inventory, data.model, spec)
    ax = viz.spectra(spec.select(station="S001"), fits)
    ```

    More in the [guide](../user-guide/viz.qmd#spectra).
    """
    keys = [*_SPECTRUM_CODES]
    frequency = spectra.get_array("frequency")
    combined = spectra.get_array("combined").astype(bool)  # (floats if it is empty)
    codes = {key: spectra.get_array(key)[combined].astype(str) for key in keys}
    rows = pd.DataFrame(codes)
    amplitude, noise = spectra.data[combined], spectra.get_array("noise")[combined]
    if_none(rows, "spectra: there are no combined ones", MissingWaveformWarning)
    if fits is not None:
        model = ["spectral_level", "fc", "t_star", "n", "gamma"]
        require_columns(fits, (*keys, "phase", *model), "fits")
        fits = fits[fits["phase"] == spectra.attrs["phase"]]
        fitted = rows.merge(fits[keys + model], on=keys)
    ax = _axes.begin(ax)
    colors: dict[str, str] = {}
    # (wide and pale below the fits, so that both can be seen)
    look: dict[str, Any] = {"lw": 1.0} if fits is None else {"lw": 2.5, "alpha": 0.5}
    for k, event in enumerate(rows["event_id"]):
        label = None if event in colors else event  # (one entry in the legend)
        color = colors.setdefault(event, f"C{len(colors)}")
        ax.plot(frequency, amplitude[k], color=color, label=label, **look)
        ax.plot(frequency, noise[k], ":", color=color, lw=0.8)
    if fits is not None:
        ink, label = ax.xaxis.label.get_color(), "fit"
        for level, *shape, n, gamma in fitted[model].dropna().to_numpy():
            size = source_spectrum(frequency, 0.0, *shape, n=n, gamma=gamma)
            curve = level * 10 ** (1.5 * size)
            ax.plot(frequency, curve, "--", color=ink, lw=1.2, label=label)
            label = None
    ax.set(xscale="log", yscale="log")
    ax.set(xlabel="Frequency (Hz)", ylabel="Displacement amplitude (m·s)")
    return _axes.end(ax, show)
