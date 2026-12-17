"""Locate earthquakes with Hypoinverse (hyp2000)."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Sequence
from typing import Any, cast

import numpy as np
import xarray as xr
from obspy import UTCDateTime

from seis.core import tables as T
from seis.core.stations import StationLookup, StationsLike
from seis.core.times import to_datetime64, to_utcdatetimes
from seis.locate.hypoinverse import DEFAULTS, _catalog
from seis.test.reference._programs import ProgramError, run_program
from seis.test.reference._workdir import working_directory
from seis.test.reference.hypoinverse.formats import (
    PhaseLine,
    read_archive,
    station_line,
    summary_header,
    terminator_line,
    write_crh,
)

_ONSET = {"impulsive": "I", "emergent": "E"}
_POLARITY = {"positive": "U", "negative": "D"}


def _given(x: float) -> float | None:
    return None if math.isnan(x) else x


def write_inputs(
    workdir,
    inputs: _catalog.Inputs,
    stations: StationsLike,
    velocity_model: xr.Dataset,
    *,
    trials_on_terminator: bool,
    fix_depth: bool,
    delays: dict | None = None,
) -> dict:
    """
    Write the station, crust and phase files for a run into ``workdir``.

    Event numbers (the Hypoinverse event IDs) are rows of ``inputs.events``
    plus 1. Each event's trial (if any) is written to its archive header,
    or with ``trials_on_terminator`` (``H71`` terminator format 1) to its
    terminator. Returns a mapping from (event number, network, station,
    location, channel, phase) to the row of the pick in ``inputs.picks``.

    The station file has a line for each picked channel, with coordinates
    looked up in ``stations`` here, not taken from the port's station table,
    so that the oracle checks the port's station handling, and with the
    ``delays`` (``_catalog.check_delays()``) as the station's delays of
    both crust models.
    """
    delays = delays or {}
    write_crh(os.path.join(workdir, "seis_p.crh"), velocity_model, "P")
    write_crh(os.path.join(workdir, "seis_s.crh"), velocity_model, "S")

    lookup = StationLookup(stations)
    # each station row at the time of its first pick (its epoch)
    first = inputs.picks.drop_duplicates("station_row").set_index("station_row")
    station_lines = []
    for row, (net, sta, loc, cha) in enumerate(
        inputs.stations[list(_catalog.NSLC)].itertuples(index=False)
    ):
        c = lookup.get(net, sta, loc, cha, first["time"].get(row))
        station_lines.append(
            # the receiver's elevation, as the port gives it
            station_line(
                sta,
                net,
                cha,
                loc,
                c.latitude,
                c.longitude,
                c.elevation - c.depth,
                delays=(delays.get((sta, "P"), 0.0),) * 2,
            )
        )
    phase_text = []
    pick_rows = {}
    picks = inputs.picks
    times = to_utcdatetimes(picks["time"].to_numpy())
    rows = list(
        zip(
            *(picks[c].tolist() for c in (*_catalog.NSLC, "phase", "onset")),
            picks["polarity"].tolist(),
            picks["code"].tolist(),
            times,
            strict=True,
        )
    )
    offsets = inputs.offsets
    # The port's phase cards (P and S of a channel on one line when the S
    # fits the line's seconds), in the port's order.
    starts = inputs.card_starts()
    # itertuples gives namedtuples (the stubs say plain tuples)
    events = cast(Iterable[Any], inputs.events.itertuples(index=False))
    for e, ev in enumerate(events):
        if offsets[e] == offsets[e + 1]:
            continue
        event_number = e + 1
        out_lines: list[PhaseLine] = []
        for k in range(offsets[e], offsets[e + 1]):
            net, sta, loc, cha, phase, onset, polarity, code, time = rows[k]
            pick_rows[(event_number, net, sta, loc, cha, phase)] = k
            if starts[k]:
                out_lines.append(PhaseLine(sta, net, cha, loc))
            line = out_lines[-1]
            onset = _ONSET.get(onset, " ")
            if phase == "P":
                line.p_time, line.p_onset, line.p_weight = time, onset, code
                line.p_polarity = _POLARITY.get(polarity, " ")
            else:
                line.s_time, line.s_onset, line.s_weight = time, onset, code
        first = min(times[offsets[e] : offsets[e + 1]])
        time = first if math.isnan(ev.origin_time) else UTCDateTime(ev.origin_time)
        lat, lon = _given(ev.latitude), _given(ev.longitude)
        # the file's km of the model depth (m)
        depth = _given(ev.model_depth / 1000.0)
        if trials_on_terminator:
            header = summary_header(time, 0.0, 0.0, 0.0, event_number)
            given = not math.isnan(ev.origin_time)
            terminator = terminator_line(
                event_number,
                "-" if fix_depth else " ",
                depth,
                time=time if given else None,
                latitude=lat if lat is not None and lon is not None else None,
                longitude=lon if lat is not None and lon is not None else None,
            )
        else:
            # A zero value in the header is Hypoinverse's "not given".
            header = summary_header(
                time, lat or 0.0, lon or 0.0, depth or 0.0, event_number
            )
            terminator = terminator_line(event_number, "-" if fix_depth else " ")
        phase_text.append(header)
        phase_text.extend(ln.format() for ln in out_lines)
        phase_text.append(terminator)
    with open(os.path.join(workdir, "seis.sta"), "w") as fh:
        fh.write("\n".join(station_lines) + "\n")
    with open(os.path.join(workdir, "seis.phs"), "w") as fh:
        fh.write("\n".join(phase_text) + "\n")
    return pick_rows


def command_file(
    *,
    trial_depth: float,
    fix_depth: bool,
    trials_on_terminator: bool,
    min_stations: int,
    reading_error: float,
    commands: Sequence[str] = (),
) -> str:
    """
    Return the Hypoinverse command (.hyp) file for a location run
    (``trial_depth`` in m, written in km).
    """
    terminator = 1 if trials_on_terminator else 3
    lines = [
        "200 T 1900 0",
        "LET 5 2 3 2 2",
        f"H71 1 {terminator} 3",
        "STA 'seis.sta'",
        "CRH 1 'seis_p.crh'",
        "CRH 2 'seis_s.crh'",
        "SAL 1 2",
        f"ZTR {trial_depth / 1000.0:.2f} {'T' if fix_depth else 'F'}",
        f"MIN {min_stations}",
        f"ERR {reading_error:.3f}",
        "ERF T",
        "REP F F",
        "TOP F",
        "LST 0 0 0",
        "KPR 2",
        "COP 3",
        "CAR 1",
        "PHS 'seis.phs'",
        "PRT 'seis.prt'",
        "SUM 'seis.sum'",
        "ARC 'seis.arc'",
        *commands,
    ]
    return "\n".join(lines) + "\n"


def locate(
    catalog,
    stations: StationsLike,
    velocity_model: xr.Dataset,
    *,
    trial_depth: float | None = None,
    fix_depth: bool | None = None,
    use_catalog_trial: bool | None = None,
    min_stations: int | None = None,
    reading_error: float | None = None,
    weight_thresholds: Sequence[float] | None = None,
    delays: Sequence[tuple[str, str, float]] | None = None,
    commands: Sequence[str] = (),
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
):
    """
    Locate the events of a catalog with Hypoinverse.

    The catalog is read, and the results written, by the same code as
    `seis.locate.hypoinverse.locate()` (``seis.locate.hypoinverse._catalog``), and
    the defaults are its `seis.locate.hypoinverse.DEFAULTS`.

    Parameters
    ----------
    catalog
        An ObsPy or obsplus pydantic ``Catalog`` (or ``Event``) or event
        tables, with P and S picks. Picks on channels without coordinates
        or without a time, and second P or S picks of a channel, are left
        out with a warning.
    stations
        Inventory or DataFrame with the coordinates of the picked channels.
    velocity_model
        1D model (`seis.core.velocity.layered_model()`). Its top is
        taken as the station datum: Hypoinverse homogeneous-layer (CRH)
        models place stations on the model surface, and S travel times use
        the model's S velocities.
    trial_depth
        Trial depth in m below the model top (ZTR command, in km), used
        for events without a catalog depth.
    fix_depth
        Hold each event's depth fixed at its trial depth: the catalog depth
        when used, else ``trial_depth``. The trials are then written to the
        terminators (``H71`` terminator format 1), as Hypoinverse ignores
        fix codes with trials from the archive headers (format 3).
    use_catalog_trial
        Start from each event's reference origin, as
        `seis.locate.hypoinverse.locate()` describes (the depth converted to
        a model depth with the depth datum at the origin's epicenter);
        otherwise Hypoinverse starts below the earliest station.
    min_stations
        Minimum number of stations for a location (MIN command).
    reading_error
        Assumed reading and timing error in s (ERR command).
    weight_thresholds
        Pick uncertainties (s) at or below which weight codes 0, 1, 2 and 3
        are assigned, as in `seis.locate.hypoinverse.locate()`.
    delays
        Station delays ``(station, phase, delay s)``, as in
        `seis.locate.hypoinverse.locate()`, written to the station file to
        the hundredth of a second. A station's P and S delays must be
        equal (``ValueError`` otherwise): with a separate S model
        (``SAL``) the original locates S readings with the P model's delay
        set and only lists the S model's (``hyloc.for``, ``hylst.for``).
    commands
        Extra Hypoinverse commands (e.g. ``["DIS 4 50 1 3"]``) appended to the
        command file before locating.
    workdir
        Directory in which to keep the run files; a temporary one is used
        and deleted when None.
    timeout
        Seconds after which the run is aborted.

    Returns
    -------
    The catalog in which every located event has a new preferred origin
    with arrivals linked to the picks. Events Hypoinverse could not locate
    are unchanged, listed in one ``LocationFailedWarning``.
    """
    T.check_input(catalog)
    trial_depth = float(DEFAULTS.value("trial_depth", trial_depth))
    fix_depth = bool(DEFAULTS.value("fix_depth", fix_depth))
    use_catalog_trial = DEFAULTS.value("use_catalog_trial", use_catalog_trial)
    min_stations = int(DEFAULTS.value("min_stations", min_stations))
    reading_error = float(DEFAULTS.value("reading_error", reading_error))
    station_delays = _catalog.check_delays(DEFAULTS.value("delays", delays))
    for station, _ in station_delays:
        p, s = (station_delays.get((station, ph), 0.0) for ph in ("P", "S"))
        if p != s:
            raise ValueError(
                f"delays: the original applies a station's P delay to its S "
                f"readings; {station} has P {p:g} s and S {s:g} s"
            )
    inputs = _catalog.collect(
        catalog,
        stations,
        weight_thresholds=DEFAULTS.value("weight_thresholds", weight_thresholds),
        use_catalog_trial=use_catalog_trial,
    )
    if use_catalog_trial:
        _catalog.trial_model_depths(
            inputs,
            _catalog.layered_model(velocity_model, "P"),
            trial_depths=[trial_depth],
        )
    # Hypoinverse honours fix codes only with terminator trials, and takes
    # the header time as a trial origin time.
    trials_on_terminator = fix_depth or not use_catalog_trial
    with working_directory(workdir) as wd:
        pick_rows = write_inputs(
            wd,
            inputs,
            stations,
            velocity_model,
            trials_on_terminator=trials_on_terminator,
            fix_depth=fix_depth,
            delays=station_delays,
        )
        with open(os.path.join(wd, "seis.hyp"), "w") as fh:
            fh.write(
                command_file(
                    trial_depth=trial_depth,
                    fix_depth=fix_depth,
                    trials_on_terminator=trials_on_terminator,
                    min_stations=min_stations,
                    reading_error=reading_error,
                    commands=commands,
                )
            )
        proc = run_program(
            "hyp2000", cwd=wd, stdin="@seis.hyp\nLOC\nSTO\n", timeout=timeout
        )
        arc = os.path.join(wd, "seis.arc")
        if not os.path.exists(arc):
            raise ProgramError("hyp2000", proc.returncode, proc.stdout, proc.stderr)
        archive = read_archive(arc)
    n_events = len(inputs.events)
    located = {
        res.event_id - 1: res
        for res in archive
        if res.event_id is not None and 1 <= res.event_id <= n_events
    }
    _catalog.warn_failed(
        inputs,
        {e: "not located by Hypoinverse" for e in range(n_events) if e not in located},
    )
    results = _results(inputs, located, pick_rows, station_delays)
    return T.output_results(catalog, inputs.tables, results)


def _results(
    inputs: _catalog.Inputs, located: dict, pick_rows: dict, delays: dict
) -> dict:
    """
    The origin and arrival rows (`seis.locate.hypoinverse._catalog.results()`)
    of the archive events ``located`` (event row: archive event), their
    readings matched to the picks, with the station ``delays`` written to
    the station file (to the hundredth of a second). The archive's km
    become metres here.
    """
    events = sorted(located)
    sols = [located[e] for e in events]
    axes = np.array([s.principal_errors for s in sols], dtype=np.float64).reshape(
        len(sols), 3, 3
    )
    km = ("depth", "model_depth", "erh", "erz", "min_distance")
    solutions = {
        "event": np.array(events, dtype=np.int64),
        "time": to_datetime64([s.time for s in sols]),
        **{
            key: np.array([getattr(s, attr) for s in sols], dtype=np.float64)
            * (1000.0 if key in km else 1.0)
            for key, attr in (
                ("latitude", "latitude"),
                ("longitude", "longitude"),
                ("depth", "depth"),
                ("model_depth", "depth_km"),
                ("datum", "datum_m"),
                ("rms", "rms"),
                ("erh", "erh"),
                ("erz", "erz"),
                ("gap", "gap"),
                ("min_distance", "min_distance_km"),
            )
        },
        "error_azimuth": axes[:, :, 0],
        "error_dip": axes[:, :, 1],
        "error_length": axes[:, :, 2] * 1000.0,
        "remark": [s.fix_flag for s in sols],
        "quality": [""] * len(sols),
    }
    picks = inputs.picks
    readings = {c: [] for c in (*_catalog.READING_COLUMNS, "delay")}
    for e, res in zip(events, sols, strict=True):
        for ph in res.phases:
            key = (
                ph.network,
                ph.station,
                "" if ph.location == "--" else ph.location,
                ph.channel,
            )
            for phase, time, resid, weight in (
                ("P", ph.p_time, ph.p_residual, ph.p_weight),
                ("S", ph.s_time, ph.s_residual, ph.s_weight),
            ):
                row = pick_rows.get((e + 1, *key, phase))
                if time is None or row is None:
                    continue
                for column, value in (
                    ("event", e),
                    ("pick_id", picks["pick_id"].iat[row]),
                    ("network", ph.network),
                    ("station", ph.station),
                    ("phase", phase),
                    # 9.99 s is the largest residual the archive can hold.
                    ("residual", math.nan if abs(resid) >= 9.99 else resid),
                    ("weight", weight),
                    ("distance", ph.distance_km * 1000.0),
                    ("azimuth", ph.azimuth),
                    ("takeoff", ph.takeoff),
                    ("delay", round(delays.get((ph.station, phase), 0.0), 2)),
                ):
                    readings[column].append(value)
    return _catalog.results(inputs, solutions, readings)
