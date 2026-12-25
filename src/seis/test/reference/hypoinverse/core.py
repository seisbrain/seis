"""Locate earthquakes with Hypoinverse (hyp2000)."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from obspy import UTCDateTime

from seis.core.earth import ModelLike, model_for
from seis.core.stations import StationLookup, StationsLike
from seis.core.times import to_datetime64, to_utcdatetimes
from seis.exceptions import ProgramError
from seis.locate._failed import output_results, warn_not_located
from seis.locate.hypoinverse import SETTINGS, _catalog, io
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory
from seis.test.reference.hypoinverse.formats import (
    PhaseLine,
    station_line,
    summary_header,
    terminator_line,
    write_crh,
)

_ONSET = {"impulsive": "I", "emergent": "E"}
_POLARITY = {"positive": "U", "negative": "D"}
#: The columns of an archive's header (`io.read_archive()`) that are used.
_HEADER = (
    *("minute", "seconds", "latitude", "longitude", "depth", "geoid_depth"),
    *("depth_type", "datum", "rms", "erh", "erz", "gap", "min_distance"),
    *("error_azimuth", "error_dip", "error_length", "remark"),
)


def _given(x: float) -> float | None:
    return None if math.isnan(x) else x


def write_inputs(
    workdir,
    inputs: _catalog.Inputs,
    stations: StationsLike,
    velocity_model: ModelLike,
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
    min_picks: int,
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
        f"MIN {min_picks}",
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
    velocity_model: ModelLike,
    *,
    delays: Sequence[tuple[str, str, float]] = (),
    start_from: str = "catalog",
    trial_depth: float | None = None,
    fix_depth: bool = False,
    min_picks: int = 4,
    reading_error: float = 0.1,
    weight_thresholds: Sequence[float] = SETTINGS["weight_thresholds"],
    commands: Sequence[str] = (),
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
):
    """
    Locate the events of a catalog with Hypoinverse.

    The catalog is read, and the results written, by the same code as
    `seis.locate.hypoinverse.locate()` (``seis.locate.hypoinverse._catalog``), and
    the defaults are its own.

    Parameters
    ----------
    catalog
        An ObsPy ``Catalog`` (or ``Event``) or event tables, with P and S
        picks. Picks on channels without coordinates
        or without a time, and second picks of a channel and phase hint, are
        left out with a warning.
    stations
        Inventory or DataFrame with the coordinates of the picked channels.
    velocity_model
        A `seis.LayeredModel()`, a table of layers, or the path of a file. Its top is
        taken as the station datum: Hypoinverse homogeneous-layer (CRH)
        models place stations on the model surface, and S travel times use
        the model's S velocities.
    delays
        Station delays ``(station, phase, delay s)``, as in
        `seis.locate.hypoinverse.locate()`, written to the station file to
        the hundredth of a second. A station's P and S delays must be
        equal (``ValueError`` otherwise): with a separate S model
        (``SAL``) the original locates S readings with the P model's delay
        set and only lists the S model's (``hyloc.for``, ``hylst.for``).
    start_from
        ``"catalog"``: from each event's reference origin, as
        `seis.locate.hypoinverse.locate()` does. ``"station"``: Hypoinverse
        starts below the earliest station.
    trial_depth
        One trial depth in m below the model top (ZTR command, in km) of every
        event; without one an event starts at its catalog depth, else at 5000 m.
    fix_depth
        Hold each event's depth fixed at its trial depth. The trials are then
        written to the terminators (``H71`` terminator format 1), as Hypoinverse
        ignores fix codes with trials from the archive headers (format 3).
    min_picks
        Minimum number of readings for a location (MIN command).
    reading_error
        Assumed reading and timing error in s (ERR command).
    weight_thresholds
        Pick uncertainties (s) at or below which weight codes 0, 1, 2 and 3
        are assigned, as in the `settings` of `seis.locate.hypoinverse.locate()`.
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
    keep their origins, listed in one ``LocationFailedWarning``.
    """
    velocity_model = model_for("Hypoinverse", velocity_model)
    _catalog.check_start(start_from)
    station_delays = _catalog.check_delays(delays)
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
        weight_thresholds=_catalog.check_thresholds(weight_thresholds),
        start_from=start_from,
    )
    from_catalog = start_from == "catalog"
    if from_catalog and trial_depth is None:
        p_model = _catalog.crust_model(velocity_model, "P")
        _catalog.trial_model_depths(inputs, p_model, legacy=True)
    # Hypoinverse honours fix codes only with terminator trials, and takes
    # the header time as a trial origin time.
    trials_on_terminator = fix_depth or not from_catalog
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
                    trial_depth=5000.0 if trial_depth is None else trial_depth,
                    fix_depth=fix_depth,
                    trials_on_terminator=trials_on_terminator,
                    min_picks=min_picks,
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
        with open(arc, encoding="utf-8", errors="replace") as fh:
            # A datum below -999 m overflows its columns; no station is at 9999 m.
            text = re.sub(r"(?m)^(.{170})\*{4}", r"\g<1>9999", fh.read())
        archive = io.read_archive(text=text)
    n_events = len(inputs.events)
    number = archive["header_event_id"]
    number = np.where(number != 0, number, archive["terminator_event_id"])
    located = {
        n - 1: row for row, n in enumerate(number.tolist()) if 1 <= n <= n_events
    }
    ids = inputs.events["event_id"]
    failed = {
        ids.iloc[e]: "not located by Hypoinverse"
        for e in range(n_events)
        if e not in located
    }
    warn_not_located(failed)
    results = _results(inputs, archive, located, pick_rows)
    return output_results(
        catalog, inputs.tables, results, _catalog.PROGRAM, "Hypoinverse", failed
    )


def _results(
    inputs: _catalog.Inputs, archive: dict, located: dict, pick_rows: dict
) -> dict:
    """
    The origin and arrival rows (`seis.locate.hypoinverse._catalog.results()`)
    of the events ``located`` (event row: row of the ``archive``), their
    readings matched to the picks, with the station delays the archive
    lists (to the hundredth of a second).
    """
    events = np.array(sorted(located), dtype=np.int64)
    rows = np.array([located[e] for e in events.tolist()], dtype=np.int64)
    header = {k: np.asarray(archive[f"header_{k}"])[rows] for k in _HEADER}
    header["datum"] = np.where(header["datum"] == 9999, np.nan, header["datum"])
    # A blank depth below sea level is read as 0; its type is blank too.
    below_sea = np.isin(header["depth_type"], ["G", "M"])
    solutions = {
        **header,
        "event": events,
        "time": to_datetime64(header["minute"]) + _nanoseconds(header["seconds"]),
        "depth": np.where(below_sea, header["geoid_depth"], header["depth"]),
        "model_depth": header["depth"],
        "remark": [r.strip() for r in header["remark"]],
        "quality": [""] * len(events),
    }
    event_of = np.full(len(archive["header_minute"]), -1)
    event_of[rows] = events
    event = event_of[archive["phase_event"]]
    channel = [
        (net, sta, "" if loc == "--" else loc, cha)
        for net, sta, loc, cha in zip(
            *(archive[f"phase_{k}"] for k in ("network", "station", "location")),
            archive["phase_channel"],
            strict=True,
        )
    ]
    readings = []
    for phase in ("P", "S"):
        p = phase.lower()
        keys = zip((event + 1).tolist(), channel, strict=True)
        pick = np.array([pick_rows.get((e, *c, phase), -1) for e, c in keys], dtype=int)
        keep = archive[f"has_{p}"] & (pick >= 0)
        residual = archive[f"{p}_residual"]
        columns = {
            "event": event,
            "network": archive["phase_network"],
            "station": archive["phase_station"],
            # 9.99 s is the largest residual the archive can hold.
            "residual": np.where(np.abs(residual) >= 9.99, np.nan, residual),
            "weight": archive[f"{p}_weight"],
            "distance": archive["phase_distance"],
            "azimuth": archive["phase_azimuth"],
            "takeoff": archive["phase_takeoff"],
            "delay": archive[f"{p}_delay"],
        }
        table = pd.DataFrame(columns)[keep]
        pick_id = inputs.picks["pick_id"].to_numpy()[pick[keep]]
        readings.append(table.assign(pick_id=pick_id, phase=phase))
    return _catalog.results(inputs, solutions, pd.concat(readings))


def _nanoseconds(seconds: np.ndarray) -> np.ndarray:
    return np.round(seconds * 1e9).astype("timedelta64[ns]")
