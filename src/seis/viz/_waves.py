"""Pictures of waveforms, dispersion and instrument responses."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from seis.core import _lanes, select
from seis.core._checks import require_columns
from seis.core._warn import if_none, warn
from seis.core.times import epoch_ns
from seis.inventory import Response
from seis.pick._catalog import _text, read_picks
from seis.surface import _picking
from seis.viz import _axes
from seis.warnings import MissingWaveformWarning, PickSkippedWarning

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: Colour and line style of the picks of a phase.
_PICKS = {"P": ("C0", "-"), "S": ("C1", (0, (1.5, 1.0))), "": ("C2", (0, (0.6, 0.6)))}


# ------------------------------------------------------------------ records


def _zeros(lanes: _lanes.Lanes, reference_time) -> tuple[np.ndarray, str]:
    """The time (ns) that is zero for each of the ``lanes``, and its name."""
    name = isinstance(reference_time, str)
    own = lanes.coordinate(reference_time) if name else [None]
    if any(time is not None for time in own):
        zeros = epoch_ns(own)
    else:
        try:
            zeros = np.full(len(lanes), epoch_ns(reference_time))
        except ValueError:
            zeros = epoch_ns([None])
        reference_time = pd.Timestamp(int(zeros[0]))
    if np.isnat(zeros.view("M8[ns]")).any():
        raise ValueError(
            "reference_time: must be a time, or a coordinate that all the waveforms "
            "have with one"
        )
    return zeros, str(reference_time)


def _rows(lanes: _lanes.Lanes, zeros: np.ndarray) -> list[list[int]]:
    """The lanes of each row: those of one channel that lie beside one another
    on the axis, as the parts of a record with gaps."""
    begin, end = lanes.start - zeros, lanes.end - zeros
    rows = []
    for channel in lanes.by_channel:
        found: list[list[int]] = []
        for k in channel:
            for row in found:
                if ((end[row] < begin[k]) | (end[k] < begin[row])).all():
                    row.append(k)
                    break
            else:
                found.append([k])
        rows += found
    return rows


def _of_station(network, station, lanes: _lanes.Lanes, k: int) -> np.ndarray:
    """Which of the codes are those of lane ``k``."""
    return (network == lanes.network[k]) & (station == lanes.station[k])


def _pairs(lanes: _lanes.Lanes, made: _lanes.Lanes) -> dict[int, np.ndarray]:
    """The synthetic seismograms ``made`` of the station, the component and the
    time of each of the ``lanes`` that has any."""
    component = np.array([code[-1:] for code in made.channel])
    pairs = {}
    for k in range(len(lanes)):
        same = _of_station(made.network, made.station, lanes, k) & (
            component == lanes.channel[k][-1:]
        )
        same &= (made.start <= lanes.end[k]) & (made.end >= lanes.start[k])
        if same.any():
            pairs[k] = np.flatnonzero(same)
    if not pairs:
        raise ValueError(
            "synthetics: none has the station, the component and the time of a record"
        )
    return pairs


def _draw_picks(ax: Axes, picks, lanes, rows, axis) -> None:
    """A mark for each pick on every row of its station that has its time."""
    given = read_picks(picks)
    if given.tables is None:
        kind = select.phase_kind(given.picks["phase_hint"])
    else:  # (with those of the arrivals)
        kind = select.phase_kind(select._hints(given.tables)[0])
    time = epoch_ns(given.picks["time"])
    usable = ~select.rejected(given.picks)
    codes = [_text(given.picks, c) for c in ("network", "station")]
    drawn = 0
    for phase, (color, style) in _PICKS.items():
        x, y = [], []
        for height, row in enumerate(rows):
            for k in row:
                here = usable & (kind == phase) & _of_station(*codes, lanes, k)
                here &= (time >= lanes.start[k]) & (time <= lanes.end[k])
                x.append(axis(time[here], k))
                y.append(np.full(here.sum(), height))
        x, y = np.concatenate(x), np.concatenate(y)
        drawn += len(x)
        if len(x):
            # (the onset itself stays free, and large waves lie on the marks)
            look: dict[str, Any] = {"color": color, "ls": style, "lw": 1.8}
            ax.vlines(x, y - 0.46, y - 0.3, label=phase or "other", zorder=1.5, **look)
            ax.vlines(x, y + 0.3, y + 0.46, zorder=1.5, **look)
    if usable.any() and not drawn:
        warn(PickSkippedWarning, "picks: none has the station and the time of a record")


def records(
    waveforms,
    picks=None,
    *,
    synthetics=None,
    reference_time=None,
    label: str | None = None,
    ax: Axes | None = None,
    show: bool = False,
) -> Axes:
    """
    Draw waveforms, a row for each channel, with picks and synthetic seismograms.

    The channels are in the order of their first records, from the top down. Each row is
    scaled by the largest amplitude in it, with zero at its name. Records of a channel
    that overlap on the time axis, such as the windows of several events lined up at
    their picks, have rows of their own, one below another.

    Parameters
    ----------
    waveforms : Patch, Spool or anything `seis.spool()` reads
        The records. Filter them first; one with an offset is flat until
        `patch.detrend()` takes it out.
    picks : path, Catalog, Event, EventTables or pandas.DataFrame, optional
        A catalog or a table of picks. A pick is marked above and below the trace on
        every row of its station (the same network and station code) that has a record
        at its time: solid for P, dashed for S and dotted for other phases. Rejected
        picks are left out.
    synthetics : Patch, Spool or anything `seis.spool()` reads, optional
        Seismograms to draw over the records of the same station, component (the last
        letter of the channel code) and time, on one scale with them: in the same unit
        and with the same filter. The records are then wide and pale.
    reference_time : datetime-like or str, optional
        A time, or the name of a coordinate of the waveforms that has one for each of
        them (``"reference_time"`` of the windows of `seis.waveform.trim_to()`). The
        axis is then in seconds after it. Without it, the axis has the time of day
        (UTC).
    label : str, optional
        The name of these records in the legend.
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

    source = examples.make_source(n_events=1, n_stations=3)
    ax = viz.records(source.waveforms, source.catalog)
    ```

    More in the [guide](../user-guide/viz.qmd#records).
    """
    lanes = _lanes.given_lanes(waveforms)
    made = _lanes.lanes([] if synthetics is None else synthetics)
    over = _pairs(lanes, made) if len(lanes) and len(made) else {}
    zeros = np.zeros(len(lanes), dtype=np.int64)
    name = "" if reference_time is None else str(reference_time)
    if name and len(lanes):
        zeros, name = _zeros(lanes, reference_time)
    rows = _rows(lanes, zeros)

    def axis(ns, k):
        """Times (ns) of lane ``k`` as the axis has them."""
        after = np.asarray(ns, dtype=np.int64) - zeros[k]
        return after / 1e9 if name else after.view("M8[ns]")

    def curve(of, j, k):
        """The times and the samples of lane ``j`` of ``of``, on the axis of ``k``."""
        x = of.samples(j).astype(np.float64)
        time = of.times(np.arange(len(x)), np.full(len(x), j)).view(np.int64)
        return axis(time, k), x

    ax = _axes.begin(ax, height=min(1.0 + 0.3 * len(rows), 12.0))
    n = len({line.get_color() for line in ax.lines})
    color = f"C{n + 3}" if n else ax.xaxis.label.get_color()
    look: dict[str, Any] = {"color": color, "lw": 0.8, "ls": _axes.LINES[n % 4]}
    look["label"] = label
    if over:  # (wide and pale below the synthetics, so that both can be seen)
        look |= {"lw": 2.5, "alpha": 0.4, "ls": "-"}
    thin = {"color": "C3", "lw": 0.9, "label": "synthetics"}
    for height, row in enumerate(rows):
        curves = [(*curve(lanes, k, k), look) for k in row]
        curves += [(*curve(made, j, k), thin) for k in row for j in over.get(k, ())]
        largest = max(np.abs(x[np.isfinite(x)]).max(initial=0) for _, x, _ in curves)
        for time, x, style in curves:
            ax.plot(time, height - 0.45 * x / (largest or 1.0), **style)
            style["label"] = None  # (one entry in the legend)
    if picks is not None and rows:
        _draw_picks(ax, picks, lanes, rows, axis)
    # (every row has its name while the names have room, 12 points each)
    room = ax.get_window_extent().height * 72.0 / ax.figure.dpi
    step = max(1, math.ceil(12.0 * len(rows) / room))
    shown = range(0, len(rows), step)
    ax.set_yticks(shown, [lanes.ids[rows[height][0]] for height in shown])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlabel(f"Time after {name} (s)" if name else "Time (UTC)")
    if not name:
        from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

        ticks = AutoDateLocator()
        ax.xaxis.set_major_locator(ticks)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(ticks))
    return _axes.end(ax, show)


# --------------------------------------------------------------- dispersion


def dispersion(
    result,
    *,
    against: Literal["period", "frequency"] = "period",
    label: str | None = None,
    units: _axes.Units = "km",
    ax: Axes | None = None,
    show: bool = False,
) -> Axes:
    """
    Draw dispersion curves of surface waves, or an image that they are picked on.

    To draw curves on their image, call it for the image and then for the curves on the
    same axes.

    Parameters
    ----------
    result : pandas.DataFrame, Patch or Spool
        Curves: a table of `seis.surface.dispersion()`, `measure_dispersion()` or
        `pick_dispersion()`, or the ``fit`` of `invert_dispersion()`. Velocities
        with an ``uncertainty`` are points with bars, others lines, and those
        ``predicted`` lines too. Or an image: the patch of
        `seis.surface.dispersion_energy()` for one record, or those of DASCore's
        ``dispersion_phase_shift`` for one or several shots, whose mean is drawn.
        Energies are relative to the largest at each period.
    against : str, default "period"
        The horizontal axis: ``"period"`` (s) or ``"frequency"`` (Hz).
    label : str, optional
        The name of the curves in the legend, before the wave and the mode if there are
        several. An image has none.
    units : str, default "km"
        The unit of the velocities, ``"km"`` for km/s or ``"m"`` for m/s.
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

    from seis import surface, viz
    from seis.core import velocity

    model = velocity.layered_model(
        [0.0, 5_000.0, 30_000.0],
        [5_500.0, 6_300.0, 8_100.0],
        [3_200.0, 3_600.0, 4_500.0],
        density=[2_600.0, 2_800.0, 3_300.0],
    )
    curves = surface.dispersion(model, np.geomspace(1.0, 30.0, 40))
    ax = viz.dispersion(curves)
    ```

    More in the [guide](../user-guide/viz.qmd#dispersion).
    """
    if against not in ("period", "frequency"):
        raise ValueError(f"against: must be 'period' or 'frequency', got {against!r}")
    unit = _axes.metres(units)
    if isinstance(result, pd.DataFrame):
        needs = ("wave", "velocity_type", "period", "velocity")
        require_columns(result, needs, "curves")
        if_none(result, "curves: there are none", MissingWaveformWarning)
        ax = _axes.begin(ax)
        _draw_curves(ax, result, against, label, unit)
    elif label is not None:
        raise ValueError("label: is for curves; an image has no entry in the legend")
    else:
        image = _picking.read(result)
        sizes = [
            dict(zip(p.dims, p.shape, strict=True)) for p in _picking.spool(result)
        ]
        if sum(size.get("record", 0) for size in sizes) > 1:
            raise ValueError(
                "image: must be of one record: energy.select(record=0, samples=True)"
            )
        ax = _axes.begin(ax)
        if image is None:
            if_none((), "image: there is none", MissingWaveformWarning)
        else:
            _draw_image(ax, image, against, unit)
    ax.set_xscale("log")
    # (labels at 1, 2 and 5 times the powers of ten do not run into each other)
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ax.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Period (s)" if against == "period" else "Frequency (Hz)")
    ax.set_ylabel(f"Velocity ({units}/s)")
    return _axes.end(ax, show)


def _draw_image(ax: Axes, image, against, unit) -> None:
    """The mean of the images, from no colour to that of the text, for light and
    for dark paper."""
    from matplotlib.colors import LinearSegmentedColormap

    x = image.frequency if against == "frequency" else 1.0 / image.frequency
    y = 1.0 / image.slowness / unit
    ink = ax.xaxis.label.get_color()
    shades = LinearSegmentedColormap.from_list("ink", [(ink, 0.0), (ink, 1.0)])
    look: dict[str, Any] = {"shading": "nearest", "rasterized": True}
    ax.pcolormesh(x, y, image.mean.T, cmap=shades, zorder=0, **look)


def _draw_curves(ax: Axes, curves: pd.DataFrame, against, label, unit) -> None:
    """A curve for each wave, velocity type and mode of the table ``curves``."""
    by = [c for c in ("wave", "velocity_type", "mode") if c in curves]
    groups = curves.sort_values("period").groupby(by)
    for names, rows in groups:
        wave, velocity_type, *mode = cast(tuple, names)
        name = " ".join(
            [wave.capitalize(), velocity_type, *(f"mode {m}" for m in mode)]
        )
        if label is not None:
            name = label if len(groups) == 1 else f"{label}, {name}"
        n = len(ax.get_legend_handles_labels()[1])
        color, line = f"C{n}", _axes.LINES[n % len(_axes.LINES)]
        x = rows["period"].to_numpy()
        x = x if against == "period" else 1.0 / x
        y = rows["velocity"].to_numpy() / unit
        if "uncertainty" in rows:
            bars = rows["uncertainty"].to_numpy() / unit
            fmt = _axes.MARKERS[n % len(_axes.MARKERS)]
            ax.errorbar(
                x, y, bars, fmt=fmt, ms=4, elinewidth=1, color=color, label=name
            )
        else:
            ax.plot(x, y, line, color=color, label=name)
        if "predicted" in rows:
            ax.plot(x, rows["predicted"].to_numpy() / unit, line, color=color)


# ----------------------------------------------------------------- response


def response(
    response: Response,
    *,
    output: str = "VEL",
    phase: bool = False,
    frequency_min: float = 0.001,
    label: str | None = None,
    ax: Axes | None = None,
    show: bool = False,
) -> Axes:
    """
    Draw an instrument response up to half the sampling rate of its channel.

    Parameters
    ----------
    response : seis.inventory.Response
        That of a channel, as `Inventory.get_response()` gives it.
    output : str, default "VEL"
        The ground motion: ``"DISP"`` (m), ``"VEL"`` (m/s) or ``"ACC"`` (m/s²); or
        ``"DEF"``, what the instrument takes (the label has no unit).
    phase : bool, default False
        Draw the phase (degrees) in place of the amplitude.
    frequency_min : float, default 0.001
        The lowest frequency (Hz).
    label : str, optional
        The name in the legend; without it, the codes of the channel.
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

    inv = seis.read_inventory("stations.xml")
    ax = viz.response(inv.get_response("BW.RJOB..EHZ", "2009-08-24"))
    ```

    More in the [guide](../user-guide/viz.qmd#response).
    """
    half = response._inventory.channels["sampling_rate"].iloc[0] / 2
    if frequency_min >= half:
        raise ValueError(
            f"frequency_min: must be below {half:g} Hz, got {frequency_min}"
        )
    frequency = np.geomspace(frequency_min, half, 1000)
    values = response.spectrum(frequency, output=output)
    ax = _axes.begin(ax)
    n = len(ax.lines)
    line, name = _axes.LINES[n % len(_axes.LINES)], label or response.seed_id
    if phase:
        y = np.degrees(np.angle(values))
        # (no line across the picture where the phase goes from -180 to 180 degrees)
        y[1:][np.abs(np.diff(y)) > 180] = np.nan
        ax.plot(frequency, y, line, color=f"C{n}", label=name)
        ax.set(yticks=range(-180, 181, 90), ylim=(-190, 190), ylabel="Phase (°)")
    else:
        ax.plot(frequency, np.abs(values), line, color=f"C{n}", label=name)
        given = response.output_units or "output"
        given = "counts" if given.lower() in ("count", "counts") else given
        motion = {"DISP": "m", "VEL": "m/s", "ACC": "m/s²"}.get(output.upper())
        unit = f" ({given} per {motion})" if motion else ""
        ax.set(yscale="log", ylabel=f"Amplitude{unit}")
    ax.set(xscale="log", xlabel="Frequency (Hz)")
    return _axes.end(ax, show)
