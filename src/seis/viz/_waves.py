"""Pictures of waveforms, dispersion and instrument responses."""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from seis._seis.response import ground_motion
from seis.core import _lanes, select
from seis.core import tables as T
from seis.core._checks import positive, require_columns
from seis.core.times import epoch_ns
from seis.inventory import Response
from seis.surface import _picking
from seis.viz import _axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: The id of a line of `records()`: the call, the height and the name of its row.
_ROW = re.compile(r"seis-records-(\d+)-(\d+)-(.*)")
#: What the axes hold where the horizontal axis has the time of day.
_BY_DAY = "records at their times"
#: Colour and line style of the picks of a phase.
_PICKS = {"P": ("C0", "-"), "S": ("C1", "--"), "other": ("C2", ":")}


# ------------------------------------------------------------------ records


def _zeros(lanes: _lanes.Lanes, reference_time) -> tuple[np.ndarray, str]:
    """The time (ns) that is zero for each of the ``lanes``, and its name."""
    if isinstance(reference_time, str):
        times = lanes.coordinate(reference_time)
        if any(time is not None for time in times):
            if any(time is None or pd.isna(time) for time in times):
                raise ValueError(f"waveforms: some have no {reference_time}")
            return epoch_ns(times), reference_time
    try:
        zero = epoch_ns(reference_time)
    except ValueError:
        zero = epoch_ns(None)
    if zero.shape or np.isnat(zero.view("M8[ns]")):
        raise ValueError(
            "reference_time: must be a time or the name of a coordinate of the "
            f"waveforms that holds one, got {reference_time!r}"
        )
    name = str(pd.Timestamp(int(zero)))
    return np.full(len(lanes), zero), name.rstrip("0") if "." in name else name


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


def _heights(ax: Axes, names: list[str]) -> tuple[list[int], int]:
    """The height of each row on the axes: that of the row of the same name that is
    there, or on axes that share theirs, else below the others. And how many calls
    drew records there."""
    drawn = [
        (one, *found.groups())
        for one in ax.get_shared_y_axes().get_siblings(ax)
        for line in one.lines
        if (found := _ROW.fullmatch(str(line.get_gid())))
    ]
    calls = 1 + max((int(call) for one, call, *_ in drawn if one is ax), default=-1)
    there = dict(sorted({(int(height), name) for _, _, height, name in drawn}))
    left: dict[str, list[int]] = {}
    for height, name in there.items():
        left.setdefault(name, []).append(height)
    for name, count in Counter(names).items():
        if name in left and len(left[name]) != count:
            raise ValueError(
                f"ax: has {len(left[name])} row(s) of {name.split()[0]}, and the "
                f"waveforms {count}: which belong together is not known; draw all "
                "of them, or use other axes"
            )
    heights = []
    free = (height for height in itertools.count() if height not in there)
    for name in names:
        height = left[name].pop(0) if name in left else next(free)
        there[height] = name
        heights.append(height)
    from matplotlib import rcParams
    from matplotlib.font_manager import FontProperties

    # (every row has its name while the names have room)
    room = ax.get_window_extent().height / ax.figure.dpi * 72.0
    font = FontProperties(size=rcParams["ytick.labelsize"])
    size = 1.2 * font.get_size_in_points()
    bottom = max(there) + 1
    shown = sorted(there)[:: math.ceil(bottom * size / room)]
    # (after the codes of a row's channel is its zero)
    ax.set_yticks(shown, [there[height].split(" ")[0] for height in shown])
    ax.set_ylim(bottom - 0.4, -0.6)
    return heights, calls


def _of_station(what: str, rows, lanes: _lanes.Lanes, k: int) -> np.ndarray:
    """Which ``rows`` (picks or synthetics, ``what`` they are) are of the station of
    lane ``k``. A network that is not given on one side is that of the other, if there
    is one alone."""
    station = lanes.station[k]
    here = np.asarray(rows.station) == station
    networks = np.asarray(rows.network)
    theirs = set(networks[here])
    ours = set(np.asarray(lanes.network)[np.asarray(lanes.station) == station])
    known = sorted((theirs | ours) - {""})
    if theirs and len(known) > 1 and "" in theirs | ours:
        raise ValueError(
            f"{what}: the station {station} is in the networks {', '.join(known)}; "
            "give the network of each of its records and of its " + what
        )
    return here & ((networks == lanes.network[k]) | (len(known) < 2))


def _pairs(lanes: _lanes.Lanes, made: _lanes.Lanes) -> dict[int, list[int]]:
    """The synthetic seismograms ``made`` of the station, the component and the
    time of each of the ``lanes`` that has any."""
    component = np.array([code[-1:].upper() for code in made.channel])
    pairs = {}
    for k in range(len(lanes)):
        same = _of_station("synthetics", made, lanes, k)
        same &= component == lanes.channel[k][-1:].upper()
        same &= (made.start <= lanes.end[k]) & (made.end >= lanes.start[k])
        if same.any():
            pairs[k] = np.flatnonzero(same).tolist()
    if not pairs:
        raise ValueError(
            "synthetics: none has the station, the component and the time of a record"
        )
    return pairs


def _read_picks(picks) -> tuple[pd.DataFrame, np.ndarray]:
    """The picks that were not rejected, and the phase of each: P, S or other."""
    if isinstance(picks, pd.DataFrame) and "event_id" not in picks:
        select.check_picks(picks, ("station", "phase_hint", "time"))
        table = select._pick_table(picks)
        hint = table["phase_hint"].to_numpy(dtype=object)
    else:
        tables = T.to_tables(picks)
        table, hint = tables.picks, select._hints(tables)[0]
    usable = ~select.rejected(table)
    kind = select.phase_kind(hint)
    return table[usable], np.where(kind == "", "other", kind)[usable]


def _draw_picks(ax: Axes, time, kind, on: list[tuple], axis) -> None:
    """A mark for each pick, of its ``time`` (ns) and ``kind``, at each place that it
    is ``on``: the row's height, the lane, and which picks are of its station and
    time."""
    named = ax.get_legend_handles_labels()[1]
    for phase, (color, style) in _PICKS.items():
        x, y = [], []
        for height, k, of_lane in on:
            here = of_lane[kind[of_lane] == phase]
            x.append(axis(time[here], k))
            y.append(np.full(len(here), height))
        x, y = np.concatenate(x), np.concatenate(y)
        if len(x):
            # (the onset itself stays free, and large waves lie on the marks)
            look: dict[str, Any] = {
                "colors": color,
                "linestyles": style,
                "lw": 1.8,
                "zorder": 1.5,
            }
            name = "" if phase in named else phase
            ax.vlines(x, y - 0.46, y - 0.3, label=name, **look)
            ax.vlines(x, y + 0.3, y + 0.46, **look)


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

    The rows are in the order of the waveforms, from the top down, each scaled by the
    largest amplitude in it, with zero at its name. Records of a channel that overlap on
    the time axis, such as the windows of several events lined up at their picks, have
    rows of their own.

    Parameters
    ----------
    waveforms : Patch, Spool or anything `seis.spool()` reads
        The records. Filter them first; one with an offset is flat until
        `patch.detrend()` takes it out.
    picks : path, Catalog, Event, EventTables or pandas.DataFrame, optional
        A catalog or a table of picks. A pick is marked above and below the trace on
        every row of its station that has a record at its time: solid for P, dashed for
        S and dotted for other phases. Rejected picks are left out. Without a network it
        is of the station of that code, an error where several networks have one.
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
        Where to draw; without it, a new figure. A second call on the same axes draws
        over the rows of the same channels, and of the same ``reference_time`` where
        each has its own, in another colour and line style and on a scale of its own.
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
    lanes = _lanes.some(waveforms)
    made = None if synthetics is None else _lanes.some(synthetics)
    zeros, name = np.zeros(len(lanes), dtype=np.int64), ""
    if reference_time is not None:
        zeros, name = _zeros(lanes, reference_time)
    rows = _rows(lanes, zeros)
    over = {} if made is None else _pairs(lanes, made)
    time = kind = np.empty(0)
    of_lane = []
    if picks is not None:
        table, kind = _read_picks(picks)
        time = epoch_ns(table["time"])
        for k in range(len(lanes)):
            here = _of_station("picks", table, lanes, k)
            here &= (time >= lanes.start[k]) & (time <= lanes.end[k])
            of_lane.append(np.flatnonzero(here))

    def axis(ns, k):
        """Times (ns) of lane ``k`` as the axis has them."""
        after = np.asarray(ns, dtype=np.int64) - zeros[k]
        return after / 1e9 if name else after.view("M8[ns]")

    # (what goes on one row has one zero too: the windows of different picks have not)
    names = [f"{lanes.ids[k]} {zeros[k]}" for k, *_ in rows]
    holds = f"records in seconds after {name}" if name else _BY_DAY
    for one in ax.get_shared_x_axes().get_siblings(ax) if ax else []:
        there = vars(one).get("_seis_holds", holds)
        if (
            one is not ax
            and _axes.number(one, "records")
            and (there == _BY_DAY) != (holds == _BY_DAY)
        ):
            raise ValueError(
                f"ax: shares its times with axes of {there}, and this is {holds}"
            )
    ax = _axes.begin(ax, holds, height=min(1.0 + 0.3 * len(rows), 12.0))
    heights, n = _heights(ax, names)
    color = f"C{n + 3}" if n else _axes.ink(ax)
    look: dict[str, Any] = {
        "color": color,
        "lw": 0.8,
        "ls": _axes.LINES[n % len(_axes.LINES)],
    }
    if over:  # (wide and pale below the synthetics, so that both can be seen)
        thin = {"color": f"C{n + 3}", "lw": 0.9, "ls": look["ls"]}
        look |= {"lw": 2.5, "alpha": 0.4, "ls": "-"}
    for row, height, code in zip(rows, heights, names, strict=True):
        shown = [lanes.samples(k) for k in row]
        over_row = [(made, k) for k in row if made is not None and k in over]
        shown += [of.samples(j) for of, k in over_row for j in over[k]]
        # (as floats: the lowest integer has no absolute value)
        ends = [
            f(x[np.isfinite(x)], initial=0) for x in shown for f in (np.min, np.max)
        ]
        size = 0.45 / (max(abs(float(end)) for end in ends) or 1.0)

        def draw(of, j, k, look, size=size, height=height):
            """Lane ``j`` of ``of`` in this row, at the times of lane ``k``."""
            x = of.samples(j).astype(np.float64)
            time = of.times(np.arange(len(x)), np.full(len(x), j)).view(np.int64)
            return ax.plot(axis(time, k), height - x * size, **look)[0]

        for k in row:
            drawn = draw(lanes, k, k, look)
            drawn.set_gid(f"seis-records-{n}-{height}-{code}")
            for j in over.get(k, ()):
                made_line = draw(made, j, k, thin)
    drawn.set_label(label)
    if over:
        made_line.set_label("synthetics" if label is None else f"{label}, synthetics")
    if of_lane:
        lanes_of = zip(rows, heights, strict=True)
        on = [(height, k, of_lane[k]) for row, height in lanes_of for k in row]
        _draw_picks(ax, time, kind, on, axis)
    if name:
        ax.set_xlabel(f"Time after {name} (s)")
    else:
        ticks, says = _axes.dates()
        ax.xaxis.set_major_locator(ticks)
        ax.xaxis.set_major_formatter(says)
        ax.set_xlabel("Time (UTC)")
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
        `pick_dispersion()`, or the second result of `invert_dispersion()`. Velocities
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
        Where to draw; without it, a new figure. Each curve on the same axes takes the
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
    holds = f"velocities in {units}/s against {against}"
    if isinstance(result, pd.DataFrame):
        needs = ("wave", "velocity_type", "period", "velocity")
        require_columns(result, needs, "curves")
        if result["velocity"].isna().all():
            raise ValueError("curves: the table has no velocities")
        ax = _axes.begin(ax, holds)
        _draw_curves(ax, result, against, label, unit)
    elif label is not None:
        raise ValueError("label: is for curves; an image has no entry in the legend")
    else:
        image = _picking.read(result)
        records = [
            p.shape[p.get_axis("record")]
            for p in _picking.spool(result)
            if "record" in p.dims
        ]
        if sum(records) > 1:
            raise ValueError(
                f"image: must be of one record, got {sum(records)}: select one with "
                "energy.select(record=0, samples=True)"
            )
        ax = _axes.begin(ax, holds)
        from matplotlib.colors import LinearSegmentedColormap

        x = image.frequency if against == "frequency" else 1.0 / image.frequency
        y = 1.0 / image.slowness / unit
        # (from no colour to that of the text, for light and for dark paper)
        ends = [(_axes.ink(ax), alpha) for alpha in (0.0, 1.0)]
        shades = LinearSegmentedColormap.from_list("ink", ends)
        look: dict[str, Any] = {
            "cmap": shades,
            "shading": "nearest",
            "rasterized": True,
            "zorder": 0,
        }
        _axes.mark(ax, ax.pcolormesh(x, y, image.mean.T, **look), "image")
    ax.set_xscale("log")
    _axes.few_labels(ax.xaxis)
    ax.set_xlabel("Period (s)" if against == "period" else "Frequency (Hz)")
    ax.set_ylabel(f"Velocity ({units}/s)")
    return _axes.end(ax, show)


def _draw_curves(ax: Axes, curves: pd.DataFrame, against, label, unit) -> None:
    """A curve for each wave, velocity type and mode of the table ``curves``."""
    by = [c for c in ("wave", "velocity_type", "mode") if c in curves]
    every = curves.groupby(by, dropna=False)
    groups = [(names, rows) for names, rows in every if rows["velocity"].notna().any()]
    for names, rows in groups:
        wave, velocity_type, *mode = cast(tuple, names)
        n = _axes.number(ax, "curve")
        rows = rows.sort_values("period")
        columns = [c for c in ("velocity", "uncertainty", "predicted") if c in rows]
        rows = rows[["period", *columns]].astype("Float64").astype(np.float64)
        x = rows["period"].to_numpy()
        x = x if against == "period" else 1.0 / x
        y = rows["velocity"].to_numpy() / unit
        name = " ".join(
            [
                str(wave).capitalize(),
                str(velocity_type),
                *(
                    f"mode {int(m) if isinstance(m, float) else m}"
                    for m in mode
                    if pd.notna(m)
                ),
            ]
        )
        name = (
            name if label is None else label if len(groups) == 1 else f"{label}, {name}"
        )
        color, line = f"C{n}", _axes.LINES[n % len(_axes.LINES)]
        if "uncertainty" in rows:
            bars = rows["uncertainty"].to_numpy() / unit
            marker = _axes.MARKERS[n % len(_axes.MARKERS)]
            look: dict[str, Any] = {
                "marker": marker,
                "ms": 4,
                "elinewidth": 1,
                "ls": "none",
            }
            drawn = ax.errorbar(x, y, bars, color=color, label=name, **look)[0]
        else:
            drawn = _line(ax, x, y, line, color=color, label=name)
        _axes.mark(ax, drawn, "curve")
        if "predicted" in rows:
            _line(ax, x, rows["predicted"].to_numpy() / unit, line, color=color)


def _line(ax: Axes, x, y, style: str, **look):
    """A line with gaps where ``y`` is NaN; a value between two gaps is a point."""
    (drawn,) = ax.plot(x, y, style, **look)
    gap = np.concatenate([[True], np.isnan(y), [True]])
    if (alone := np.flatnonzero(gap[:-2] & ~gap[1:-1] & gap[2:])).size:
        drawn.set(marker="o", markersize=4, markevery=alone.tolist())
    return drawn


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
        ``"DEF"``, what the instrument takes (nm/s as m/s).
    phase : bool, default False
        Draw the phase (degrees) in place of the amplitude.
    frequency_min : float, default 0.001
        The lowest frequency (Hz).
    label : str, optional
        The name in the legend; without it, the codes of the channel.
    ax : matplotlib.axes.Axes, optional
        Where to draw; without it, a new figure. Each call on the same axes takes the
        next colour and line style.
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
    if not isinstance(response, Response):
        raise TypeError(
            "response: must be that of a channel, from Inventory.get_response(), got "
            f"{type(response).__name__}"
        )
    rate = response._inventory.channels["sampling_rate"].iloc[0]
    half = positive("sampling_rate", rate) / 2
    lowest = positive("frequency_min", frequency_min)
    if lowest >= half:
        raise ValueError(
            f"frequency_min: must be below half the sampling rate, {half:g} Hz, got "
            f"{lowest:g}"
        )
    frequency = np.geomspace(lowest, half, 1000)
    values = response.spectrum(frequency, output=output)
    motion = {"DISP": "m", "VEL": "m/s", "ACC": "m/s²"}
    per = motion.get(output.upper())
    if per is None:  # (also of nm/s the response is per m/s)
        kind = ground_motion(response.input_units)
        short = {"displacement": "DISP", "velocity": "VEL", "acceleration": "ACC"}
        per = motion[short[kind[0]]] if kind else response.input_units
    given = response.output_units or "output"
    given = "counts" if given.lower() in ("count", "counts") else given
    what = "Phase (°)" if phase else f"Amplitude ({given} per {per})"
    ax = _axes.begin(ax, what if not phase else f"{what} of the response to {per}")
    n = _axes.number(ax, "response")
    y = np.abs(values)
    if phase:
        y = np.degrees(np.angle(values))
        # (no line across the picture where the phase goes from -180 to 180 degrees)
        y[1:][np.abs(np.diff(y)) > 180] = np.nan
    look: dict[str, Any] = {"color": f"C{n}", "ls": _axes.LINES[n % len(_axes.LINES)]}
    (drawn,) = ax.plot(frequency, y, label=label or response.seed_id, **look)
    _axes.mark(ax, drawn, "response")
    ax.set(xscale="log", xlabel="Frequency (Hz)")
    if phase:
        ax.set(yticks=range(-180, 181, 90), ylim=(-190, 190))
    else:
        ax.set_yscale("log")
    ax.set_ylabel(what)
    return _axes.end(ax, show)
