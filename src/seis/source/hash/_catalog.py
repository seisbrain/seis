"""
Event collection and focal mechanism rows shared by `seis.source.hash` and
the reference wrapper `seis.test.reference.hash`, so both read a catalog
the same way. Both work on the shared event tables
(`seis.core.tables`), so ObsPy and pydantic catalogs and
event tables are all accepted.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from seis._patch import Spool
from seis._seis import common
from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import floats, require_columns
from seis.core._uncertainty import standard_deviation
from seis.core.geo import degrees_to_metres, gps2dist_azimuth
from seis.core.select import (
    _reference_arrivals,
    first_picks,
    join_stations,
    offsets,
    phase_picks,
    polarity_codes,
    usable_origins,
)
from seis.core.stations import StationsLike
from seis.core.velocity import _checked_1d
from seis.warnings import DataSkippedWarning, MissingStationWarning

PROGRAM = "hash"


#: What to do instead of giving HASH a 3D velocity model.
THREE_D_ALTERNATIVE = (
    "locate with seis.locate.nonlinloc.locate, which takes the 3D velocity_model and "
    "gives takeoff angles, then pass the located catalog without stations and "
    "velocity_model (HASH then uses the takeoff angles of its arrivals)"
)


def checked_model(model) -> pd.DataFrame:
    """A 1D velocity model, a table or a path, checked; 3D models are
    refused."""
    return _checked_1d(model, "HASH", THREE_D_ALTERNATIVE)


def models(velocity_model) -> list[pd.DataFrame]:
    """The checked 1D velocity models of one, a table or a path
    (`checked_model()`), or of a sequence of them."""
    # (a mapping of columns is no list of models: refused below)
    one = pd.DataFrame | Spool | Mapping | str | os.PathLike
    if isinstance(velocity_model, one):
        velocity_model = [velocity_model]
    out = [checked_model(model) for model in velocity_model]
    if not out:
        raise ValueError("velocity_model: give at least one")
    return out


#: The columns of a table of S/P ratios. It may have the other codes of the
#: channel too; HASH takes a station's ratios as they are, whatever the channel.
SP_COLUMNS = ("event_id", "network", "station", "sp_ratio")


def check_sp_ratios(sp_ratios: pd.DataFrame | None) -> pd.DataFrame | None:
    """The S/P ratio table with its columns checked (before any work)."""
    if sp_ratios is not None:
        require_columns(sp_ratios, SP_COLUMNS, "sp_ratios")
        known = (*SP_COLUMNS, "location", "channel")
        more = [str(c) for c in sp_ratios.columns if c not in known]
        if more:
            raise ValueError(
                f"sp_ratios: HASH reads {', '.join(SP_COLUMNS)} alone, not "
                f"{', '.join(more)}"
            )
    return sp_ratios


#: Columns of `Inputs.observations`.
OBSERVATION_COLUMNS = (
    "azimuth",  # degrees clockwise from north
    "takeoff",  # degrees from the downward vertical; NaN with tables
    "takeoff_sigma",  # degrees
    "distance",  # epicentral, m
    "polarity",  # +1 up, -1 down, 0 for an S/P ratio
    "impulsive",
    "log_sp",  # log10 S/P ratio, 0 for a polarity
)


@dataclass
class Inputs:
    """
    The observations of the events HASH runs on, in columns.

    ``events`` has one row per event, in the order of the catalog:
    ``event_id``, ``origin_id`` (the reference origin), ``latitude``,
    ``longitude``, ``depth`` (m below sea level), ``depth_type``,
    ``depth_error`` (m, one standard deviation) and ``random_stream``
    (the event's random stream, from its picks: `seis.core.tables.stream_ids()`).
    ``observations`` (`OBSERVATION_COLUMNS`) of event ``i`` are rows
    ``offsets[i]:offsets[i + 1]``: its polarities in pick order, then its
    S/P ratios in the order of the ratio table. ``skipped`` has the events that
    are left out, by id, and why.
    """

    tables: T.EventTables
    events: pd.DataFrame
    observations: pd.DataFrame
    offsets: np.ndarray
    skipped: dict[str, str]


def _uncertainty(given: float | None, rows, key: str, missing: float):
    """The standard deviation of each of ``rows``: ``given`` for all, else that
    of its uncertainty ``key``, and ``missing`` where it has none (NaN or 0)."""
    if given is not None:
        return np.full(len(rows), float(given))
    own = rows[f"{key}_uncertainty"].to_numpy(dtype=np.float64)
    sigma = standard_deviation(own, rows[f"{key}_confidence_level"])
    return np.where(np.isnan(own) | (own == 0), missing, sigma)


#: What an uncertainty of a catalog must be.
_KNOWN = "must be positive, or missing or 0 where it is not known"
#: The columns of `_arrival_rays()`, the least and largest value of each, and
#: the rule in the words of the arrivals table.
_RAY_LIMITS = (
    ("azimuth", -np.inf, np.inf, "arrivals.azimuth: must be finite"),
    ("takeoff", 0.0, 180.0, "arrivals.takeoff_angle: must be from 0 to 180"),
    ("takeoff_sigma", 0.0, np.inf, f"arrivals.takeoff_angle_uncertainty: {_KNOWN}"),
    ("distance", 0.0, np.inf, "arrivals.distance: must not be negative"),
)


def _refuse(values: pd.Series, low: float, high: float, rule: str, where) -> None:
    """Error for the first of ``values`` that is not finite or not from ``low``
    to ``high``, with the ``rule`` and ``where`` (of its position) it is."""
    given = values.to_numpy(dtype=np.float64)
    bad = ~(np.isfinite(given) & (given >= low) & (given <= high))
    if bad.any():
        k = int(np.argmax(bad))
        raise ValueError(f"{rule}, got {given[k]:g} {where(k)}")


def _check_rays(rows: pd.DataFrame, ids: np.ndarray, farthest: float) -> None:
    """Refuse a ray of an arrival that no ray can have, of the observations
    ``rows`` up to the distance ``farthest`` (m)."""
    rows = rows[~(rows["distance"] > farthest)]

    def where(k: int) -> str:
        row = rows.iloc[k]
        return f"at {row['network']}.{row['station']} of event {ids[row['event']]}"

    for name, low, high, rule in _RAY_LIMITS:
        _refuse(rows[name], low, high, rule, where)


def _events(tables: T.EventTables, use_tables, bottom, depth_uncertainty):
    """The events with a usable reference origin, and those left out."""
    ev = tables.events
    position = ["latitude", "longitude", "depth"]
    ref, complete, _ = usable_origins(tables, position)
    ids = ev["event_id"].to_numpy(dtype=object)
    coords = ref[position].to_numpy(dtype=np.float64)
    found = ref["found"].to_numpy()
    skipped = {
        eid: "origin without latitude, longitude or depth" if has else "no origin"
        for eid, has, ok in zip(ids, found, complete, strict=True)
        if not ok
    }
    if bottom is not None:
        deep = complete & (coords[:, 2] > bottom)
        skipped |= dict.fromkeys(ids[deep], "below the takeoff tables")
        complete &= ~deep
    keep = np.flatnonzero(complete)
    o = ref.iloc[keep]
    o = o.assign(event_id=ids[keep])
    sigma = np.nan  # (not used with the rays of the arrivals)
    if use_tables:
        sigma = _uncertainty(depth_uncertainty, o, "depth", 1000.0)
    events = pd.DataFrame(
        {
            "event_id": ids[keep],
            "source_id": ev["source_id"].to_numpy(dtype=object)[keep],
            "origin_id": o["resource_id"].to_numpy(dtype=object),
            "latitude": coords[keep, 0],
            "longitude": coords[keep, 1],
            "depth": coords[keep, 2],
            "depth_type": o["depth_type"].fillna("").to_numpy(dtype=object),
            "depth_error": sigma,
            "random_stream": T.stream_ids(tables)[keep],
        }
    )
    return events, skipped


def _station_rays(
    events: pd.DataFrame, rows: pd.DataFrame, stations
) -> tuple[pd.DataFrame, list[str]]:
    """
    Azimuth and distance (m) from each row's event (``event`` position) to
    its station (``network``, ``station``, ``location``, ``channel`` and,
    if given, ``time``), taking the coordinates as
    `seis.core.select.join_stations()` does, and the ``NET.STA`` code of
    each row left out because its station has no coordinates.
    """
    cols = ["network", "station", "location", "channel", "time"]
    joined = join_stations(rows[[c for c in cols if c in rows]], stations, how="left")
    found = joined["latitude"].notna().to_numpy()
    lost = rows[~found]
    lost = (lost["network"].astype(str) + "." + lost["station"].astype(str)).tolist()
    rows = rows[found]
    ev = rows["event"].to_numpy()
    lat0 = events["latitude"].to_numpy()[ev]
    lon0 = events["longitude"].to_numpy()[ev]
    lat = joined["latitude"].to_numpy()[found]
    lon = joined["longitude"].to_numpy()[found]
    distance, azimuth, _ = gps2dist_azimuth(lat0, lon0, lat, lon)
    rays = rows.assign(
        azimuth=azimuth,
        takeoff=np.nan,
        takeoff_sigma=0.0,
        distance=distance,
    )
    return rays, lost


def _arrival_rays(tables, picks: pd.DataFrame, takeoff_uncertainty: float | None):
    """
    The ray (azimuth, takeoff, takeoff_sigma, distance in m) of each P
    pick from the reference origin's arrival that uses it (the last one if
    several do), NaN where it has none or the arrival lacks an azimuth or
    takeoff angle, and the first such ray of each station of each event.
    The azimuth is the ray's (``takeoff_azimuth``) where the arrival has
    one, else the station's (``azimuth``).
    """
    arr = _reference_arrivals(tables)
    cols = [
        "azimuth",
        "takeoff_azimuth",
        "takeoff_angle",
        "takeoff_angle_uncertainty",
        "takeoff_angle_confidence_level",
        "distance",
    ]
    merged = picks[["event_id", "resource_id"]].merge(
        arr[["event_id", "pick_id", *cols]],
        how="left",
        left_on=["event_id", "resource_id"],
        right_on=["event_id", "pick_id"],
    )
    sigma = _uncertainty(takeoff_uncertainty, merged, "takeoff_angle", 10.0)
    dist = merged["distance"].to_numpy(dtype=np.float64)
    ray_azimuth = merged["takeoff_azimuth"].to_numpy(dtype=np.float64)
    station_azimuth = merged["azimuth"].to_numpy(dtype=np.float64)
    rays = picks.assign(
        azimuth=np.where(np.isnan(ray_azimuth), station_azimuth, ray_azimuth),
        takeoff=merged["takeoff_angle"].to_numpy(dtype=np.float64),
        takeoff_sigma=sigma,
        distance=np.where(np.isnan(dist), 0.0, degrees_to_metres(dist)),
    )
    usable = rays["azimuth"].notna() & rays["takeoff"].notna()
    by_station = rays[usable].drop_duplicates(["event", "network", "station"])
    return rays, usable.to_numpy(), by_station


#: How to get rays where arrivals lack them (`DataSkippedWarning`).
MISSING_RAY_HINT = (
    "; arrivals need a takeoff angle (relocated origins have none): give "
    "stations and a velocity_model to trace the rays in"
)

#: The ray columns of an observation.
RAY = ["azimuth", "takeoff", "takeoff_sigma", "distance"]


def _station_ray(rows: pd.DataFrame, by_station: pd.DataFrame) -> pd.DataFrame:
    """The ray of each row's event and station (NaN where none), row for row."""
    key = ["event", "network", "station"]
    # A left merge on unique right keys keeps the rows and their order.
    return rows[key].merge(by_station[key + RAY], how="left", on=key)[RAY]


def _sp_rows(
    events: pd.DataFrame, sp_ratios: pd.DataFrame, catalog_events: pd.DataFrame
) -> pd.DataFrame:
    """
    The usable (positive and finite) S/P ratios of the events as observation rows
    without a ray, in table order. A ratio belongs to the events whose
    event id or own resource id (``source_id``: an event and its copy in
    one catalog share it) is its ``event_id``. Ratios that are not positive
    finite numbers, and ratios of no event of ``catalog_events`` (the events
    table, skipped events included), are left out with a
    `DataSkippedWarning` each.
    """
    ratio = floats(sp_ratios["sp_ratio"], "sp_ratios.sp_ratio")
    ok = (ratio > 0) & np.isfinite(ratio)
    bad = sp_ratios[~ok]
    _warn.warn_events(
        DataSkippedWarning,
        "not positive finite numbers left out",
        [
            f"{e} {n}.{s} ({r})"
            for e, n, s, r in zip(
                bad["event_id"],
                bad["network"],
                bad["station"],
                bad["sp_ratio"],
                strict=True,
            )
        ],
        noun="S/P ratio(s)",
    )
    key = sp_ratios["event_id"].astype(str).to_numpy(dtype=object)
    known = np.concatenate(
        [
            catalog_events["event_id"].to_numpy(dtype=object),
            catalog_events["source_id"].to_numpy(dtype=object),
        ]
    )
    unknown = ok & ~pd.Index(key).isin(known[known != ""])
    stray = sp_ratios[unknown]
    _warn.warn_events(
        DataSkippedWarning,
        "of no event in the catalog left out",
        [
            f"{e} {n}.{s}"
            for e, n, s in zip(
                stray["event_id"], stray["network"], stray["station"], strict=True
            )
        ],
        noun="S/P ratio(s)",
        count=int(unknown.sum()),
    )
    sp = pd.DataFrame(
        {
            "key": key[ok],
            "network": sp_ratios["network"].astype(str).to_numpy(dtype=object)[ok],
            "station": sp_ratios["station"].astype(str).to_numpy(dtype=object)[ok],
            "log_sp": np.log10(ratio[ok]),
        }
    )
    n = np.arange(len(events))
    keys = pd.DataFrame(
        {
            "key": np.concatenate(
                [events["event_id"].to_numpy(dtype=object), events["source_id"]]
            ),
            "event": np.concatenate([n, n]),
        }
    )
    keys = keys[keys["key"] != ""].drop_duplicates()
    # An inner merge keeps the order of the left keys.
    out = sp.merge(keys, on="key", how="inner").drop(columns="key")
    return out.assign(location="", channel="", polarity=0, impulsive=True)


def collect(
    catalog,
    stations: StationsLike | None,
    use_tables: bool,
    *,
    sp_ratios: pd.DataFrame | None,
    takeoff_uncertainty: float | None = None,
    depth_uncertainty: float | None = None,
    bottom: float | None = None,
    farthest: float = np.inf,
) -> Inputs:
    """
    Collect the polarity (and S/P ratio) observations of each event.

    ``catalog`` is anything `seis.core.tables.to_tables()` reads. Each
    event's reference origin (preferred, else last) must have a latitude,
    longitude and depth, and with ``bottom`` (m below sea level) be no
    deeper; other events are in `Inputs.skipped`. The first P pick of each
    station with a positive or negative polarity
    (`seis.core.select.first_picks()`) becomes an observation; the others are
    not used. With ``use_tables`` the azimuth and distance of an observation
    come from the coordinates of its receiver
    (`seis.core.stations.StationLookup`); observations at stations
    without coordinates are left out with one `MissingStationWarning`.
    Otherwise they come from the reference origin's
    arrival for the pick (the ray's ``takeoff_azimuth`` where given, else
    the station ``azimuth``; takeoff angle, and distance, 0 when missing); a
    pick without
    a usable arrival takes the ray of another P arrival at the same station
    (the first in pick order, whatever its polarity), and is left out if
    there is none (one `DataSkippedWarning` for all such polarities
    and S/P ratios). S/P ratios (``sp_ratios``: event_id, network, station,
    sp_ratio) take the station's ray the same way; ratios that are not
    positive numbers, and ratios of no event in the catalog, are left out
    with one `DataSkippedWarning` for each kind. ``ValueError`` if there are
    events and no observation can be used.

    ``takeoff_uncertainty`` and ``depth_uncertainty`` count for all arrivals
    and origins; None takes their own, as standard deviations, and the
    default where there is none. An uncertainty of 0 means that none is given.
    ``ValueError`` for a negative one, and for a takeoff angle that is not from 0
    to 180 degrees, of the events with observations and of the arrivals that are
    no farther than ``farthest`` (m).
    """
    tables = T.to_tables(catalog)
    events, skipped = _events(tables, use_tables, bottom, depth_uncertainty)
    picks = phase_picks(tables.select(events["event_id"]), ("P",), arrivals=False)
    picks["event"] = pd.Index(events["event_id"]).get_indexer(picks["event_id"])
    polarity = polarity_codes(picks["polarity"]).astype(np.int64)
    impulsive = picks["onset"].fillna("").isin(["", "impulsive"])
    picks = picks.assign(
        polarity=polarity, impulsive=impulsive.to_numpy(dtype=bool), log_sp=0.0
    )
    sp = None if sp_ratios is None else _sp_rows(events, sp_ratios, tables.events)
    if len(events) and not polarity.any() and not (sp is not None and len(sp)):
        raise ValueError("catalog: no P pick has the polarity 'positive' or 'negative'")
    if use_tables:
        pol, lost = _station_rays(events, first_picks(picks[polarity != 0]), stations)
        if sp is not None:
            sp, lost_sp = _station_rays(events, sp, stations)
            lost += lost_sp
        if lost and not (len(pol) or (sp is not None and len(sp))):
            message = _warn.warning_message(
                "at stations without coordinates, and no others",
                lost,
                noun="observation(s)",
                count=len(lost),
            )
            raise ValueError(f"stations: {message}")
        _warn.warn_events(
            MissingStationWarning,
            "at stations without coordinates left out",
            lost,
            noun="observation(s)",
            count=len(lost),
        )
    else:
        rays, usable, by_station = _arrival_rays(tables, picks, takeoff_uncertainty)
        station = _station_ray(rays, by_station)
        for c in RAY:
            rays[c] = np.where(usable, rays[c].to_numpy(), station[c].to_numpy())
        pol = first_picks(rays[polarity != 0])
        has_ray = pol["azimuth"].notna()
        rayless = [pol[~has_ray]]
        pol = pol[has_ray]
        if sp is not None:
            sp = sp.assign(**_station_ray(sp, by_station))
            rayless.append(sp[sp["azimuth"].isna()])
            sp = sp[sp["azimuth"].notna()]
        ids = events["event_id"].to_numpy(dtype=object)
        for rows in (pol, sp):
            if rows is not None:
                _check_rays(rows, ids, farthest)
        lost = [
            f"{ids[e]} {n}.{s}"
            for r in rayless
            for e, n, s in zip(r["event"], r["network"], r["station"], strict=True)
        ]
        if lost and not (len(pol) or (sp is not None and len(sp))):
            raise ValueError(
                f"catalog: none of the {len(lost)} observations has an arrival with "
                f"a takeoff angle and an azimuth{MISSING_RAY_HINT}"
            )
        if lost:
            _warn.warn(
                DataSkippedWarning,
                _warn.warning_message(
                    "without an arrival ray at their station left out",
                    lost,
                    noun="observation(s)",
                    count=len(lost),
                )
                + MISSING_RAY_HINT,
            )
    parts = [pol.assign(_kind=0)]
    if sp is not None:
        parts.append(sp.assign(_kind=1))
    columns = ["event", "_kind", *OBSERVATION_COLUMNS]
    obs = pd.concat([p[columns] for p in parts], ignore_index=True)
    order = np.lexsort((obs["_kind"].to_numpy(), obs["event"].to_numpy()))
    obs = obs.iloc[order].reset_index(drop=True)
    event_offsets = offsets(obs["event"].to_numpy(), len(events))
    if use_tables:
        seen = events[np.diff(event_offsets) > 0]
        rule = f"origins.depth_uncertainty: {_KNOWN}"
        _refuse(
            seen["depth_error"],
            0.0,
            np.inf,
            rule,
            lambda k: f"of event {seen['event_id'].iloc[k]}",
        )
    observations = pd.DataFrame(
        {
            "azimuth": obs["azimuth"].to_numpy(dtype=np.float64),
            "takeoff": obs["takeoff"].to_numpy(dtype=np.float64),
            "takeoff_sigma": obs["takeoff_sigma"].to_numpy(dtype=np.float64),
            "distance": obs["distance"].to_numpy(dtype=np.float64),
            "polarity": obs["polarity"].to_numpy(dtype=np.int64),
            "impulsive": obs["impulsive"].to_numpy(dtype=bool),
            "log_sp": obs["log_sp"].to_numpy(dtype=np.float64),
        }
    )
    return Inputs(tables, events, observations, event_offsets, skipped)


#: Columns of the solutions given to `mechanism_rows()`.
SOLUTION_COLUMNS = (
    "event",  # row of Inputs.events
    "solution",  # 1 for the preferred one
    "n_solutions",
    "strike",
    "dip",
    "rake",
    "fault_plane_uncertainty",
    "aux_plane_uncertainty",
    "n_polarities",
    "n_sp_ratios",
    "misfit",
    "sp_misfit",
    "station_distribution_ratio",
    "probability",
    "azimuthal_gap",
    "takeoff_gap",
    "n_acceptable",
    "quality",
)


def _comment(s) -> str:
    text = (
        f"HASH quality {s.quality}; probability {s.probability:.2f}; "
        f"fault plane uncertainty {s.fault_plane_uncertainty:.0f} deg; "
        f"auxiliary plane uncertainty {s.aux_plane_uncertainty:.0f} deg; "
        f"takeoff gap {s.takeoff_gap:.0f} deg; "
        f"acceptable mechanisms {s.n_acceptable}; "
        f"solution {s.solution} of {s.n_solutions}"
    )
    if s.n_sp_ratios:
        text += f"; S/P ratios {s.n_sp_ratios}, misfit {s.sp_misfit:.2f}"
    return text


def mechanism_rows(
    inputs: Inputs, solutions: pd.DataFrame, notes: Sequence[str] | None = None
) -> pd.DataFrame:
    """
    New ``focal_mechanisms`` rows (`seis.core.tables.new_rows()`) of
    ``solutions`` (`SOLUTION_COLUMNS`): nodal plane 1 is the
    solution, plane 2 its auxiliary plane, and solution 1 becomes the
    event's preferred mechanism. The principal axes are those of the
    solution (without a length, so own fields in objects), and the quality
    grade, probability and number of acceptable mechanisms seis's own
    columns; these, the plane uncertainties and the
    takeoff gap also go into a comment, which ends with the ``notes``, one text
    for each event.
    """
    s = solutions
    planes = [s[k].to_numpy(dtype=np.float64) for k in ("strike", "dip", "rake")]
    aux = common.auxiliary_plane(*planes)
    axes = common.principal_axes(*planes)
    ev = s["event"].to_numpy(dtype=np.int64)
    notes = notes or [""] * len(inputs.events)
    texts = [
        (_comment(row) + notes[e],)
        for e, row in zip(ev, s.itertuples(index=False), strict=True)
    ]
    return T.new_rows(
        "focal_mechanisms",
        PROGRAM,
        event_id=inputs.events["event_id"].to_numpy(dtype=object)[ev],
        triggering_origin_id=inputs.events["origin_id"].to_numpy(dtype=object)[ev],
        strike_1=planes[0],
        dip_1=planes[1],
        rake_1=planes[2],
        strike_2=aux[0],
        dip_2=aux[1],
        rake_2=aux[2],
        preferred_plane=np.ones(len(s)),
        **{
            f"{a}_{k}": axes[:, 2 * i + j]
            for i, a in enumerate("tpn")
            for j, k in enumerate(("azimuth", "plunge"))
        },
        quality=s["quality"].astype(str).to_numpy(dtype=object),
        probability=s["probability"].to_numpy(dtype=np.float64),
        n_acceptable=s["n_acceptable"].to_numpy(dtype=np.float64),
        azimuthal_gap=s["azimuthal_gap"].to_numpy(dtype=np.float64),
        station_polarity_count=s["n_polarities"].to_numpy(dtype=np.float64),
        misfit=s["misfit"].to_numpy(dtype=np.float64),
        station_distribution_ratio=s["station_distribution_ratio"].to_numpy(
            dtype=np.float64
        ),
        preferred=s["solution"].to_numpy() == 1,
        comments=texts,
    )


__all__ = [
    "OBSERVATION_COLUMNS",
    "SOLUTION_COLUMNS",
    "Inputs",
    "check_sp_ratios",
    "collect",
    "mechanism_rows",
    "models",
]
