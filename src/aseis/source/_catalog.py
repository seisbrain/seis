"""
Inputs of `aseis.source` from event tables and streams, and its result
rows. Everything here is in SI base units; `velocity_si()` is the one
place where the velocity models' km and km/s become m and m/s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr
from obspy import Stream, Trace

from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.geo import gps2dist_azimuth
from aseis.core.select import join_stations, phase_picks, reference_origins
from aseis.core.stations import channel_table
from aseis.core.velocity import check_layered_model, velocity_at
from aseis.source._warnings import (
    EventSkippedWarning,
    MissingStationWarning,
    MissingWaveformWarning,
)

#: The program name of new rows and ids.
PROGRAM = "source"

#: Nanoseconds per second.
NS = 1_000_000_000


def velocity_si(model: xr.Dataset, depth, wave: str) -> np.ndarray:
    """
    The P or S velocity (m/s) of a 1D model at depths in metres below sea
    level (depths above the model take its first layer). The velocity
    models are in km and km/s (`aseis.core.velocity`): this is the one
    conversion, to delete when they move to SI units.
    """
    km = np.asarray(depth, dtype=np.float64) / 1000.0
    return 1000.0 * np.asarray(velocity_at(model, km, wave), dtype=np.float64)


def checked_model(velocity_model) -> xr.Dataset:
    """A 1D velocity model, from a Dataset or a file path."""
    from aseis.io import as_velocity_model

    model = as_velocity_model(
        velocity_model,
        program="aseis.source",
        only_1d="use a 1D model of the source region",
    )
    return check_layered_model(model)


def traces_of(stream) -> list[Trace]:
    """The traces of a Stream, Trace or sequence of traces, split at gaps."""
    st = Stream([stream]) if isinstance(stream, Trace) else Stream(list(stream))
    if any(np.ma.is_masked(tr.data) for tr in st):
        st = st.split()
    return list(st)


def data(tr: Trace) -> np.ndarray:
    """A trace's samples as float64 (not copied when already float64)."""
    return np.ascontiguousarray(tr.data, dtype=np.float64)


def origins(tables: T.EventTables) -> pd.DataFrame:
    """
    The reference origin of each event (`reference_origins()`) with a
    time, latitude, longitude and depth (m), indexed by event id; the
    others are left out with one `EventSkippedWarning`.
    """
    ref = reference_origins(tables)
    ok = ref["found"].to_numpy() & ref["time"].notna().to_numpy()
    for col in ("latitude", "longitude", "depth"):
        ok &= np.isfinite(ref[col].to_numpy(dtype=np.float64))
    aw.warn_events(
        EventSkippedWarning,
        "have no reference origin with a time, position and depth",
        ref.loc[~ok, "event_id"],
    )
    return ref[ok].set_index("event_id", drop=False)


def station_picks(tables: T.EventTables) -> pd.DataFrame:
    """
    The earliest P and S pick of each event at each station: columns
    event_id, network, station, p_time, s_time (``datetime64[ns]``, NaT
    for none), p_id and s_id (the picks' resource ids).
    """
    picks = phase_picks(tables, ("P", "S"), arrivals=False)
    picks = picks[picks["time"].notna()]
    keys = ["event_id", "network", "station"]
    out = picks[keys].drop_duplicates().reset_index(drop=True)
    for phase in ("P", "S"):
        p = (
            picks[picks["phase"] == phase]
            .sort_values("time", kind="stable")
            .drop_duplicates(keys)
        )
        merged = out.merge(
            p[[*keys, "time", "resource_id"]], on=keys, how="left", validate="1:1"
        )
        out[f"{phase.lower()}_time"] = merged["time"].to_numpy()
        out[f"{phase.lower()}_id"] = merged["resource_id"].fillna("").to_numpy()
    return out


def stream_index(traces: list[Trace]) -> dict[tuple[str, str], list[int]]:
    """Positions of the traces of each (network, station)."""
    index: dict[tuple[str, str], list[int]] = {}
    for i, tr in enumerate(traces):
        index.setdefault((tr.stats.network, tr.stats.station), []).append(i)
    return index


def bounds_ns(tr: Trace) -> tuple[int, int]:
    """First and last sample times of a trace (ns since 1970)."""
    return tr.stats.starttime.ns, tr.stats.endtime.ns


def covering(traces: list[Trace], positions: list[int], t_ns: int) -> list[int]:
    """
    One trace per channel among ``positions``: its first segment that
    contains ``t_ns``, else its first segment.
    """
    chosen: dict[str, tuple[int, bool]] = {}
    for i in positions:
        start, end = bounds_ns(traces[i])
        inside = start <= t_ns <= end
        previous = chosen.get(traces[i].id)
        if previous is None or (inside and not previous[1]):
            chosen[traces[i].id] = (i, inside)
    return [i for i, _ in chosen.values()]


def warn_missing_waveforms(missing: list[str]) -> None:
    aw.warn_events(
        MissingWaveformWarning,
        "picked without a trace in the stream",
        missing,
        noun="station(s)",
    )


@dataclass
class Geometry:
    """Source-station geometry of rows, in SI units."""

    #: Rows kept (with coordinates and an origin).
    keep: np.ndarray
    #: Hypocentral distance (m).
    distance: np.ndarray
    #: Azimuth from the source (degrees).
    azimuth: np.ndarray
    #: Sensor elevation (m): the station's less the burial depth.
    elevation: np.ndarray
    #: Origin depth (m below sea level).
    depth: np.ndarray
    #: Origin time (ns since 1970).
    origin_ns: np.ndarray
    #: Reference origin id.
    origin_id: np.ndarray


def _instrument_channels(rows: pd.DataFrame, chan: pd.DataFrame) -> pd.DataFrame:
    """``rows`` with each channel not in the channel table ``chan`` (a
    combined ``HHH``) replaced by the first listed channel of its
    instrument (network, station, location, band and instrument code)."""
    inst = ["network", "station", "location", "instrument"]
    first = (
        chan.assign(instrument=chan["channel"].str[:-1])
        .drop_duplicates(inst)[[*inst, "channel"]]
        .rename(columns={"channel": "member"})
    )
    found = rows.assign(instrument=rows["channel"].str[:-1]).merge(
        first, on=inst, how="left"
    )
    known = pd.MultiIndex.from_frame(
        chan[["network", "station", "location", "channel"]]
    )
    listed = pd.MultiIndex.from_frame(
        rows[["network", "station", "location", "channel"]]
    ).isin(known)
    member = found["member"].to_numpy(dtype=object)
    use = ~listed & pd.notna(member)
    return rows.assign(
        channel=np.where(use, member, rows["channel"].to_numpy(dtype=object))
    )


def geometry(rows: pd.DataFrame, refs: pd.DataFrame, stations) -> Geometry:
    """
    The geometry of ``rows`` (event_id, network, station, location,
    channel columns): hypocentral distance from the WGS84 epicentral
    distance and the depth below the sensor (the station's elevation less
    the channel's burial depth), with one
    `MissingStationWarning` for rows without station coordinates (left
    out). Rows of events without a reference origin are left out too.
    """
    chan = channel_table(stations)
    joined = join_stations(_instrument_channels(rows, chan), chan, how="left")
    pos = pd.Index(refs.index).get_indexer(rows["event_id"])
    has_origin = pos >= 0
    has_station = np.isfinite(joined["latitude"].to_numpy(dtype=np.float64))
    has_station &= np.isfinite(joined["longitude"].to_numpy(dtype=np.float64))
    aw.warn_events(
        MissingStationWarning,
        "have no coordinates",
        (rows["network"] + "." + rows["station"])[has_origin & ~has_station],
        noun="station(s)",
    )
    keep = has_origin & has_station
    p = pos[keep]
    lat = refs["latitude"].to_numpy(dtype=np.float64)[p]
    lon = refs["longitude"].to_numpy(dtype=np.float64)[p]
    depth = refs["depth"].to_numpy(dtype=np.float64)[p]
    st_lat = joined["latitude"].to_numpy(dtype=np.float64)[keep]
    st_lon = joined["longitude"].to_numpy(dtype=np.float64)[keep]
    elevation = np.nan_to_num(joined["elevation"].to_numpy(dtype=np.float64)[keep])
    elevation -= np.nan_to_num(joined["depth"].to_numpy(dtype=np.float64)[keep])
    epi, az, _ = gps2dist_azimuth(lat, lon, st_lat, st_lon)
    return Geometry(
        keep=keep,
        distance=np.hypot(epi, depth + elevation),
        azimuth=np.asarray(az, dtype=np.float64),
        elevation=elevation,
        depth=depth,
        origin_ns=refs["time"].to_numpy().astype("datetime64[ns]").view(np.int64)[p],
        origin_id=refs["resource_id"].to_numpy(dtype=object)[p],
    )


def magnitude_rows(
    events: pd.DataFrame,
    origin_ids,
    kind: str,
    mag,
    lower,
    upper,
    count,
    comments,
    preferred,
    contributions,
) -> pd.DataFrame:
    """New magnitude rows of ``kind`` (``"Mw"``, ``"Me"``, ``"ML"``), each
    with its cell of station magnitude contributions
    (`aseis.core.tables.magnitude_contributions()`)."""
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    return T.new_rows(
        "magnitudes",
        PROGRAM,
        event_id=np.asarray(events, dtype=object),
        origin_id=np.asarray(origin_ids, dtype=object),
        mag=np.asarray(mag, dtype=np.float64),
        mag_uncertainty=0.5 * (lower + upper),
        mag_lower_uncertainty=lower,
        mag_upper_uncertainty=upper,
        mag_confidence_level=np.full(len(lower), 68.27),
        magnitude_type=[kind] * len(lower),
        station_count=np.asarray(count, dtype=np.float64),
        method_id=[f"smi:local/aseis/method/{PROGRAM}/{kind}"] * len(lower),
        evaluation_mode=["automatic"] * len(lower),
        comments=list(comments),
        preferred=np.asarray(preferred, dtype=bool),
        station_magnitude_contributions=list(contributions),
    )


def contribution_cells(rows: pd.DataFrame) -> dict:
    """Per event, the contributions cell of the station magnitude
    ``rows`` (with ``event_id``, ``resource_id``, ``weight`` and
    ``residual`` columns)."""
    return {
        event: T.magnitude_contributions(
            part["resource_id"], part["weight"], part["residual"]
        )
        for event, part in rows.groupby("event_id", sort=False)
    }


def fit_station_magnitudes(
    good: pd.DataFrame, column: str, weight, event_value: pd.Series, refs, kind: str
) -> tuple[pd.DataFrame, dict]:
    """
    Station magnitudes of ``kind`` from the ``column`` of the fits
    ``good`` (of `_averages()`, with their ``weight`` in the event
    average), one per fit with a value of an event of ``event_value``
    (the event magnitudes, by event id), and their contributions cells.
    """
    fits = good.assign(weight=weight)
    if column not in fits.columns:
        fits[column] = np.nan
    fits = fits[
        fits["event_id"].isin(event_value.dropna().index)
        & np.isfinite(fits[column].to_numpy(dtype=np.float64))
    ]
    mag = fits[column].to_numpy(dtype=np.float64)
    events = fits["event_id"].to_numpy(dtype=object)

    def error(suffix):
        name = f"{column}{suffix}"
        if name in fits.columns:
            return fits[name].to_numpy(dtype=np.float64)
        return np.full(len(fits), np.nan)

    def text(name):
        if name in fits.columns:
            return fits[name].fillna("").astype(str).to_numpy(dtype=object)
        return np.full(len(fits), "", dtype=object)

    rows = pd.DataFrame(
        {
            "event_id": events,
            "resource_id": T.new_ids(PROGRAM, "station_magnitude", len(fits)),
            "mag": mag,
            "mag_lower_uncertainty": error("_lower"),
            "mag_upper_uncertainty": error("_upper"),
            "origin_id": refs.loc[events, "resource_id"].to_numpy(dtype=object),
            "network": fits["network"].to_numpy(dtype=object),
            "station": fits["station"].to_numpy(dtype=object),
            "location": text("location"),
            "channel": np.array([c[:-1] for c in text("channel")], dtype=object),
            "amplitude_id": "",
            "station_magnitude_type": kind,
            "weight": fits["weight"].to_numpy(dtype=np.float64),
            "residual": mag - event_value.reindex(events).to_numpy(dtype=np.float64),
        }
    )
    return rows, contribution_cells(rows)


def station_magnitude_events(rows: pd.DataFrame) -> pd.DataFrame:
    """The events results that attach the station magnitude ``rows``."""
    columns = [
        "event_id",
        "resource_id",
        "mag",
        "mag_lower_uncertainty",
        "mag_upper_uncertainty",
        "origin_id",
        "network",
        "station",
        "location",
        "channel",
        "amplitude_id",
        "station_magnitude_type",
    ]
    return T.new_station_magnitudes(
        PROGRAM,
        method_id=[
            f"smi:local/aseis/method/{PROGRAM}/{kind}"
            for kind in rows["station_magnitude_type"]
        ],
        **{c: rows[c].to_numpy() for c in columns},
    )


def without_preferred_magnitude(tables: T.EventTables, event_ids) -> np.ndarray:
    """Whether each of ``event_ids`` has no preferred magnitude yet."""
    ev = tables.events.set_index("event_id")["preferred_magnitude_id"]
    return (ev.reindex(pd.Index(event_ids)).fillna("") == "").to_numpy()
