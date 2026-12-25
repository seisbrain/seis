"""
Hypoinverse station, delay, crust model and archive (phase) files.

`read_stations()`, `read_delays()`, `read_crh()`, `read_crt()` and
`read_archive()` read one file as written (raw): dicts of its columns,
numbers as float64, int64 or bool arrays and text as pandas ``str`` arrays
(Arrow-backed, moved from Rust without a copy; their values are Python
``str``), lengths in m (the files' km converted). Each takes a ``path`` (a
path, ``bytes`` or a file object, compressed or not) or ``text=``.
`read_inputs()` reads a station, archive and delay file as the inputs of
`seis.locate.hypoinverse.locate()` (analysis-ready).

The writers take what `locate()` takes: a catalog, stations, station delays
and a velocity model. The file goes to ``path`` last, a path (written
atomically) or a binary file object.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from seis._seis import hypoinverse as _hyp
from seis.core import tables as T
from seis.core._objects import unique_keys
from seis.core.earth import ModelLike, model_for, to_model
from seis.core.select import NSLC, seed_ids
from seis.core.stations import (
    StationsLike,
    at_sea_level,
    channel_table,
    receiver_elevation,
)
from seis.core.times import to_datetime64
from seis.io._source import source_text, text_arrays, write_text
from seis.locate import _delays
from seis.locate.hypoinverse import _catalog

if TYPE_CHECKING:
    from seis.locate.hypoinverse.core import CrustModel


def read_stations(path=None, *, text: str | None = None) -> dict:
    """
    Read a Hypoinverse station file (format #2) as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    dict
        Columns, one row per line: station, network, component, channel
        and location (text), latitude and longitude (degrees), elevation (m)
        and weight (0 to 1).
    """
    return text_arrays(_hyp.read_stations(source_text(path, text=text)))


def write_stations(stations: StationsLike, path) -> None:
    """
    Write a Hypoinverse station file (format #2), a line per channel.

    Positions are to 0.0001 minutes and whole metres.

    Parameters
    ----------
    stations : path, Inventory or pandas.DataFrame
        The stations, as `seis.locate.hypoinverse.locate()` takes them. The
        file has no dates: a channel that moved is an error.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    table = at_sea_level(channel_table(stations))
    table = table.assign(elevation=receiver_elevation(table))
    where = ["latitude", "longitude", "elevation"]
    table = table[[*NSLC, *where]].drop_duplicates()
    moved = table[table.duplicated(list(NSLC))]
    if len(moved):
        raise ValueError(
            f"stations: {seed_ids(moved).iloc[0]} has several positions and the file "
            "no dates: select the stations of one time"
        )
    table["location"] = table["location"].replace("", "--")
    text = _hyp.write_stations(
        *(
            table[c].astype("str")
            for c in ("station", "network", "channel", "location")
        ),
        *(table[c].to_numpy(dtype=np.float64) for c in where),
    )
    write_text(path, text)


def read_delays(path=None, *, text: str | None = None) -> dict:
    """
    Read a Hypoinverse station delay file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file (it has no header line): a path, its contents, or a
        binary or text file object (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    dict
        Columns: station and network (text) and delay (s).
    """
    return text_arrays(_hyp.read_delays(source_text(path, text=text)))


def write_delays(delays, stations: StationsLike, path) -> None:
    """
    Write a Hypoinverse station delay file.

    Parameters
    ----------
    delays : sequence of (str, str, float) or pandas.DataFrame
        The station delays (s), as `seis.locate.hypoinverse.locate()` takes
        them. The file has one delay for P and S: others are an error.
        Hypoinverse multiplies it for S by its Vp/Vs (``POS``), as `locate()`
        does with the table of `read_inputs()`, but not where S has a model of
        its own (``SAL``).
    stations : path, Inventory or pandas.DataFrame
        The stations.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    known = channel_table(stations)
    by_phase = _delays.station_delays(
        _catalog.check_delays(delays), known["network"], known["station"]
    )
    places = sorted({(net, sta) for net, sta, _ in by_phase})
    p, s = (
        np.array([by_phase.get((*place, phase), 0.0) for place in places], dtype=float)
        for phase in "PS"
    )
    for (net, sta), a, b in zip(places, p.tolist(), s.tolist(), strict=True):
        if a != b:
            raise ValueError(
                f"delays: the file has one delay for P and S, {net}.{sta} has "
                f"{a:g} and {b:g} s"
            )
    codes = [sta for _, sta in places], [net for net, _ in places]
    write_text(path, _hyp.write_delays(*codes, p))


def read_crh(path=None, *, text: str | None = None) -> CrustModel:
    """
    Read a Hypoinverse CRH (layered) model file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    CrustModel
        The velocities of one wave, for `seis.locate.hypoinverse.legacy.locate()`.
    """
    return _hyp.read_crh(source_text(path, text=text))[1]


def write_crh(
    velocity_model: ModelLike | CrustModel, path, *, phase: str = "P"
) -> None:
    """
    Write a Hypoinverse CRH file, the velocities of one wave in layers.

    Its depths are below the top of the model, where Hypoinverse has the stations.
    Velocities (km/s) and depths (km) have three decimals, from 10 on two.
    Neighbours whose velocities are the same in the file are written as one
    layer. Any number of layers is written; the original Hypoinverse 1.41
    reads only the first 20 and ignores the rest without a word.

    Parameters
    ----------
    velocity_model : LayeredModel, pandas.DataFrame, str, PathLike or CrustModel
        A `seis.LayeredModel()`, a table of layers, or the path of a file; or a
        `CrustModel` of layers, which has the velocities of one wave.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    phase : str, default "P"
        ``"P"`` or ``"S"``: which velocities to write. For P the model
        needs no ``vs``.
    """
    if phase not in ("P", "S"):
        raise ValueError(f"phase: must be 'P' or 'S', got {phase!r}")
    if not isinstance(velocity_model, _hyp.CrustModel):
        model = to_model(velocity_model)
        # (any ratio: the program asks for vs, the file of P does not)
        ratio = None if "vs" in model._numbers else 2.0
        model = model_for("Hypoinverse", model, vp_vs_ratio=ratio)
        if ratio and phase == "S":
            raise ValueError("phase S needs vs, which this model doesn't have: add it")
        velocity_model = _catalog.crust_model(model, phase)
    write_text(path, _hyp.write_crh(f"seis {phase}", velocity_model))


def read_crt(path=None, *, text: str | None = None) -> CrustModel:
    """
    Read a Hypoinverse CRT (travel-time table) model file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    CrustModel
        The table model.
    """
    return _hyp.read_crt(source_text(path, text=text))


def write_crt(velocity_model: CrustModel, path) -> None:
    """
    Write a travel-time table model as a Hypoinverse CRT file.

    Parameters
    ----------
    velocity_model : CrustModel
        A table model (``CrustModel.table``).
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.
    """
    write_text(path, _hyp.write_crt(velocity_model))


def read_archive(path=None, *, text: str | None = None) -> dict:
    """
    Read a Hypoinverse Y2000 archive (phase) file as written.

    Parameters
    ----------
    path : str, os.PathLike, bytes or file object, optional
        The file: a path, its contents, or a binary or text file object
        (compressed or not).
    text : str, optional
        The file's text, instead of ``path``.

    Returns
    -------
    dict
        Columns per event: ``header_*`` (time as ``header_minute``, epoch
        seconds of the minute, plus ``header_seconds``; latitude and
        longitude in degrees; ``header_depth`` in m, below sea level where
        ``header_depth_type`` is ``G`` and else below the top of the model,
        and ``header_geoid_depth`` in m below sea level;
        ``header_min_distance`` and the errors in m, ``header_error_*`` of
        shape ``(n, 3)``; ``header_datum`` in m above sea level),
        ``has_terminator`` and ``terminator_*`` (``terminator_depth`` in
        m; ``terminator_hour``, ``terminator_minute`` and
        ``terminator_seconds`` the clock fields as written, without a
        date). Per
        station line: ``phase_event`` (event row), ``phase_*`` (distance in
        m, takeoff in degrees from down, azimuth in degrees from north),
        ``has_p``/``has_s`` and ``p_*``/``s_*`` (times as epoch seconds,
        residuals and delays in s). Missing readings and terminators have NaN
        floats, -1 integers and empty text; blank latitudes, longitudes and
        depths read as 0. The file holds km; the columns are metres.
    """
    return text_arrays(_hyp.read_archive(source_text(path, text=text)))


def write_archive(catalog, stations: StationsLike, path) -> None:
    """
    Write a Hypoinverse Y2000 archive (phase) file for locating.

    It has the picks that `seis.locate.hypoinverse.locate()` uses, with their
    weight codes, and as the trial of each event the epicentre, depth and time
    of its preferred origin (no depth without an epicentre). The codes of a
    pick are those of its channel in ``stations``, as `write_stations()` writes
    them. Times are to 0.01 s and epicentres to 0.01 minutes, as the format has
    them.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        The events. Their numbers in the file are their positions in the
        catalog, from 1. Those without a usable pick are left out.
    stations : path, Inventory or pandas.DataFrame
        The stations.
    path : str, os.PathLike or file object
        The file: a path (written atomically) or a binary file object.

    Raises
    ------
    ValueError
        For an epicentre that has a latitude or longitude of 0 in the file, where
        it means that there is none; the message names the event.
    """
    inputs = _inputs(catalog, stations)
    _catalog.trial_model_depths(inputs, _LAYERS, legacy=True)
    picks = inputs.picks
    starts = inputs.card_starts()
    card, cards = np.cumsum(starts) - 1, picks[starts]
    # (a station table without channels has other codes than the picks)
    codes = inputs.known.iloc[inputs.stations["receiver"]]
    codes = codes.iloc[cards["station_row"]].astype("str")
    rows, event = np.unique(cards["event"], return_inverse=True)
    trial = inputs.events.iloc[rows]
    placed = trial[["latitude", "longitude"]].notna().all(axis=1)
    time = np.round(trial["origin_time"].to_numpy(), 2)
    minute = 60.0 * np.floor(time / 60.0)
    for name in ("latitude", "longitude"):
        none = 60.0 * trial[name].abs() < 0.005
        if none.any():
            raise ValueError(
                f"catalog: event {trial['event_id'][none].iloc[0]} has the {name} 0 to "
                "0.01 minutes, which means in the file that there is none"
            )
    columns: dict[str, object] = {
        "header_minute": minute,
        "header_seconds": time - minute,
        # (0 is the file's "not given")
        "header_latitude": trial["latitude"].fillna(0.0).to_numpy(),
        "header_longitude": trial["longitude"].fillna(0.0).to_numpy(),
        "header_depth": trial["model_depth"].where(placed).fillna(0.0).to_numpy(),
        "header_event_id": rows + 1,
        "phase_event": event,
        "phase_minute": 60.0 * np.floor(cards["seconds"].to_numpy() / 60.0),
        **{f"phase_{c}": codes[c] for c in NSLC},
        "phase_location": codes["location"].replace("", "--"),
        "phase_component": np.full(len(cards), ""),
    }
    onset = picks["onset"].map({"impulsive": "I", "emergent": "E"}).fillna(" ")
    polarity = picks["polarity"].map({"positive": "U", "negative": "D"}).fillna(" ")
    for phase, remark in (("P", onset + "P" + polarity), ("S", onset + "S")):
        mine = (picks["phase"] == phase).to_numpy()
        at, name = card[mine], phase.lower()
        for key, values, none in (
            ("has_" + name, np.ones(len(picks), dtype=bool), False),
            (name + "_remark", remark.to_numpy(dtype=object), ""),
            (name + "_weight_code", picks["code"].to_numpy(), 0),
            (name + "_time", picks["seconds"].to_numpy(), 0.0),
        ):
            column = np.full(len(cards), none, dtype=values.dtype)
            column[at] = values[mine]
            columns[key] = column
    write_text(path, _hyp.write_archive(columns))


def read_inputs(stations, archive, *, delays=None) -> dict:
    """
    Read Hypoinverse station, archive and delay files as the keywords of
    `seis.locate.hypoinverse.locate()`.

    ```python
    inputs = hypo.io.read_inputs("a.sta", "a.phs", delays="a.del")
    located = hypo.locate(**inputs, velocity_model=model)
    ```

    Parameters
    ----------
    stations : str, os.PathLike, bytes or file object
        A station file (format #2): a path, its contents, or a binary or
        text file object (compressed or not), as for `read_stations()`.
    archive : str, os.PathLike, bytes or file object
        A Y2000 archive (phase) file, likewise.
    delays : str, os.PathLike, bytes or file object, optional
        A station delay file, likewise.

    Returns
    -------
    dict
        - ``catalog`` (`seis.core.tables.EventTables`): the events, by their
          Hypoinverse numbers (the second of a number is ``<number>#2``), with
          their P and S picks. A weight code of 1 to 3 is the pick uncertainty
          (s) to which `locate()` gives that code. A pick of code 4 or more, or
          of a channel that the station file gives the weight 0, is rejected. An
          event with an epicentre has an origin, from the trial on its
          terminator line, else from its header. Its depth is below sea level: a
          depth below the top of the model, as every trial is, is converted for a
          model of layers and the default ``ielmin``, by the stations of all its
          picks. `locate()` takes that of the picks it uses, so the depth below
          its model top can be another than in the file.
        - ``stations`` (pandas.DataFrame): the station table, without the
          channels of weight 0.
        - ``delays`` (pandas.DataFrame): ``network``, ``station`` and ``delay``
          (s): of P and, times the ``vp_vs_ratio`` of `locate()`, of S.

    Raises
    ------
    ValueError
        For what a catalog cannot hold; the message names the event or the
        station.
    """
    st = pd.DataFrame(read_stations(stations)).drop(columns="component")
    st["location"] = st["location"].replace("--", "")
    d = read_archive(archive)
    ids = pd.Series(unique_keys([str(i) for i in d["header_event_id"]]), dtype="str")
    limits = np.array([np.nan, *_hyp.DEFAULTS["weight_thresholds"][1:]])
    picks = []
    for phase in "PS":
        has = d[f"has_{phase.lower()}"]
        code = d[f"{phase.lower()}_weight_code"][has]
        picks.append(
            pd.DataFrame(
                {
                    "line": np.flatnonzero(has),
                    "event_id": ids.iloc[d["phase_event"][has]].array,
                    "time": _card_times(d[f"{phase.lower()}_time"][has]),
                    **{c: d[f"phase_{c}"][has] for c in NSLC},
                    "phase_hint": phase,
                    "uncertainty": np.where(code < 4, limits[code % 4], np.nan),
                    "evaluation_status": np.where(code < 4, "", "rejected"),
                }
            )
        )
    table = pd.concat(picks).sort_values("line", kind="stable", ignore_index=True)
    table["location"] = table["location"].replace("--", "")
    weight = _channel_weights(table, st)
    table.loc[weight == 0.0, "evaluation_status"] = "rejected"
    part = (weight > 0.0) & (weight < 1.0) & (table["evaluation_status"] == "")
    if part.any():
        raise ValueError(
            f"stations: {seed_ids(table[part]).iloc[0]} has a weight between 0 and 1, "
            "and picks: give it the weight 1 or 0"
        )
    every, used = st.drop(columns="weight"), st["weight"] == 1.0
    st = every[used].reset_index(drop=True)
    origins, of_model = _origins(d, ids)
    catalog = T.to_tables(
        {
            "events": pd.DataFrame({"event_id": ids}),
            "origins": origins,
            "picks": table.drop(columns="line"),
        }
    )
    if len(of_model):
        catalog = _below_sea_level(catalog, every, of_model)
    de = pd.DataFrame(read_delays(text="") if delays is None else read_delays(delays))
    # The last line of a station counts, as in Hypoinverse.
    de = de.drop_duplicates(["network", "station"], keep="last")
    de = de.merge(st[["network", "station"]].drop_duplicates())
    delays = de[["network", "station", "delay"]]
    return {"catalog": catalog, "stations": st, "delays": delays}


def _channel_weights(picks: pd.DataFrame, stations: pd.DataFrame) -> np.ndarray:
    """The weight of the channel of each pick in a station file, 1 of one that
    it doesn't list; ``ValueError`` if one of the files has no network codes."""
    first = stations.drop_duplicates(list(NSLC))
    weight = picks[list(NSLC)].merge(first, how="left")["weight"].fillna(1.0)
    blank = (picks["network"] == "").to_numpy()
    named = (stations["network"] != "").to_numpy()
    here = picks["station"]
    lost = np.where(
        blank,
        here.isin(stations["station"][named]) & ~here.isin(stations["station"][~named]),
        here.isin(stations["station"][~named]) & ~here.isin(stations["station"][named]),
    )
    if lost.any():
        files = ("archive", "station") if blank[lost][0] else ("station", "archive")
        raise ValueError(
            f"the {files[0]} file has no network code for {here[lost].iloc[0]} and the "
            f"{files[1]} file has one: write the same in both"
        )
    return weight.to_numpy()


def _origins(d: dict, ids: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """
    The origins of an archive's events, and the events whose depth in them is
    below the top of the model, not below sea level.

    The trial of a terminator line goes before the header. A header that
    Hypoinverse wrote has a flag: ``G`` for a depth below sea level, ``M`` for
    one below the top of the model, whose height, the datum, it has too. The
    header of a phase file has none and a trial depth. Trial depths are below
    the top of the model; one of 0 is none, as in Hypoinverse.
    """

    def refuse(events: np.ndarray, what: str) -> None:
        if events.any():
            raise ValueError(f"archive: event {ids[events].iloc[0]} has {what}")

    fixed = np.isin(np.asarray(d["terminator_fix"], dtype=object), ["-", "X", "O"])
    refuse(
        fixed,
        "a fix code on its terminator line, which a catalog cannot hold: take it out, "
        "and for held depths locate with fix_depth=True",
    )

    def given(name: str) -> np.ndarray:
        x = d[name]
        return np.where(x == 0.0, np.nan, x)

    lat, lon = given("terminator_latitude"), given("terminator_longitude")
    own = np.isfinite(lat) & np.isfinite(lon)
    place = {
        "latitude": np.where(own, lat, given("header_latitude")),
        "longitude": np.where(own, lon, given("header_longitude")),
    }
    known = np.isfinite(place["latitude"]) & np.isfinite(place["longitude"])
    flag = np.asarray(d["header_depth_type"], dtype=object)
    located = np.isin(flag, ["G", "M"])
    result = d["header_depth"] - np.where(flag == "M", d["header_datum"], 0.0)
    trial = given("terminator_depth")
    trial = np.where(np.isnan(trial) & ~located, given("header_depth"), trial)
    of_model = np.isfinite(trial)
    depth = np.where(of_model, trial, np.where(located, result, np.nan))
    refuse(
        ~known & np.isfinite(depth),
        "a trial depth and no epicentre, which a catalog cannot hold: take it out, "
        "and locate with trial_depth",
    )
    clock = 60.0 * (60.0 * d["terminator_hour"] + d["terminator_minute"])
    clock = np.where(d["has_terminator"], clock + d["terminator_seconds"], 0.0)
    # (the clock has no date: it is on the day that brings it closest)
    start = d["header_minute"] + d["header_seconds"]
    day = 86400.0 * np.round((start - clock) / 86400.0)
    time = np.where(clock == 0.0, start, day + clock)
    origins = pd.DataFrame(
        {
            "event_id": ids,
            "time": _card_times(time),
            **place,
            "depth": depth,
            "preferred": True,
        }
    )
    return origins[known], ids[known & of_model]


def _card_times(seconds: np.ndarray) -> pd.DatetimeIndex:
    """Epoch seconds of cards as times: to the microsecond, as a float64 of today's
    seconds is some 100 ns off the decimals written."""
    return pd.DatetimeIndex(to_datetime64(seconds)).round("us")


def _below_sea_level(
    catalog: T.EventTables, stations: pd.DataFrame, of_model: pd.Series
) -> T.EventTables:
    """The ``catalog`` with the depths of the events ``of_model``, which are below
    the top of the model, below sea level, by the datum at their epicentres
    (none without a pick, and the depth is then NaN). As in Hypoinverse, picks
    without weight count for it, which `locate()` does not use, and it is in
    whole metres."""
    some = {
        name: rows[rows["event_id"].isin(of_model)]
        for name in ("events", "origins", "picks")
        for rows in (getattr(catalog, name),)
    }
    # (the first pick of a station counts: one that is not rejected, if any)
    picks = some["picks"].sort_values("evaluation_status", kind="stable")
    some["picks"] = picks.assign(evaluation_status="")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inputs = _inputs(T.to_tables(some), stations)
    datum = _catalog.trial_datums(inputs, _LAYERS, legacy=True)
    shift = pd.Series(0.0, index=catalog.events["event_id"])
    shift[inputs.events["event_id"]] = datum
    depth = catalog.origins["depth"] - catalog.origins["event_id"].map(shift)
    return catalog.replace(origins=catalog.origins.assign(depth=depth))


#: Any model of layers: its top is at the depth datum.
_LAYERS = _hyp.CrustModel.layered(np.ones(1), np.zeros(1))


def _inputs(catalog, stations: StationsLike) -> _catalog.Inputs:
    """The picks and trials that `locate()` takes by default."""
    limits = np.array(_hyp.DEFAULTS["weight_thresholds"])
    return _catalog.collect(
        catalog, stations, weight_thresholds=limits, start_from="catalog"
    )


__all__ = [
    "read_archive",
    "read_crh",
    "read_crt",
    "read_delays",
    "read_inputs",
    "read_stations",
    "write_archive",
    "write_crh",
    "write_crt",
    "write_delays",
    "write_stations",
]
