"""
Event collection and focal mechanism rows shared by `seis.source.hash` and
the reference wrapper `seis.test.reference.hash`, so both read a catalog
the same way. Both work on the shared event tables
(`seis.core.tables`), so ObsPy and pydantic catalogs and
event tables are all accepted.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from seis._patch import Spool
from seis._seis import common
from seis.core import _objects, _warn
from seis.core import tables as T
from seis.core._checks import code_text, floats, require_columns
from seis.core._keys import id_string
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
from seis.core.stations import StationsLike, receiver_elevation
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


def check_sp_ratios(sp_ratios: pd.DataFrame | None) -> None:
    """Check the columns of the S/P ratio table (before any work)."""
    if sp_ratios is not None:
        require_columns(sp_ratios, SP_COLUMNS, "sp_ratios")
        known = (*SP_COLUMNS, "location", "channel")
        more = [str(c) for c in sp_ratios.columns if c not in known]
        if more:
            raise ValueError(
                f"sp_ratios: HASH reads {', '.join(SP_COLUMNS)} alone, not "
                f"{', '.join(more)}"
            )


#: Columns of `Inputs.observations`.
OBSERVATION_COLUMNS = (
    "azimuth",  # degrees clockwise from north
    "takeoff",  # degrees from the downward vertical; NaN with tables
    "takeoff_sigma",  # degrees
    "distance",  # epicentral, m
    "polarity",  # +1 up, -1 down, 0 for an S/P ratio
    "impulsive",
    "log_sp",  # log10 S/P ratio, 0 for a polarity
    "pick_id",  # "" for an S/P ratio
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
    S/P ratios in the order of the ratio table. ``height`` is the mean elevation
    (m above sea level) of their sensors, NaN where none is known or with the rays
    of the arrivals. ``skipped`` has the events that are left out, by id, and why.
    """

    tables: T.EventTables
    events: pd.DataFrame
    observations: pd.DataFrame
    offsets: np.ndarray
    height: float
    skipped: dict[str, str]


def _uncertainty(given: float | None, rows, key: str, missing: float):
    """The standard deviation of each of ``rows``: ``given`` for all, else that
    of its uncertainty ``key``, and ``missing`` where it has none (NaN or 0)."""
    if given is not None:
        return np.full(len(rows), float(given))
    own = rows[f"{key}_uncertainty"].to_numpy(dtype=np.float64)
    sigma = standard_deviation(own, rows[f"{key}_confidence_level"])
    return np.where(np.isnan(own) | (own == 0), missing, sigma)


#: The columns of a catalog that are read as numbers, the least and largest
#: value of each, and what it must be. Missing ones (NaN) are allowed.
_LIMITS = {
    "azimuth": (-np.inf, np.inf, "must be finite"),
    "takeoff_azimuth": (-np.inf, np.inf, "must be finite"),
    "takeoff_angle": (0.0, 180.0, "must be from 0 to 180"),
    "distance": (0.0, np.inf, "must not be negative"),
}
_KNOWN = (0.0, np.inf, "must be positive, or missing or 0 where it is not known")


def _check_columns(table: str, rows: pd.DataFrame, names, where) -> None:
    """Refuse a value of the columns ``names`` of ``rows`` that it can't have;
    ``where`` tells of a position which row it is."""
    for name in names:
        low, high, rule = _LIMITS.get(name, _KNOWN)
        given = rows[name].to_numpy(dtype=np.float64)
        bad = ~np.isnan(given) & ~(
            np.isfinite(given) & (given >= low) & (given <= high)
        )
        if bad.any():
            k = int(np.argmax(bad))
            raise ValueError(f"{table}.{name}: {rule}, got {given[k]:g} {where(k)}")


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
    sigma = np.nan  # (not used with the rays of the arrivals)
    if use_tables:
        if depth_uncertainty is None:
            _check_columns(
                "origins",
                o,
                ["depth_uncertainty"],
                lambda k: f"of event {ids[keep[k]]}",
            )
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
    `seis.core.select.join_stations()` does, with the ``elevation`` of its
    sensor, and the ``NET.STA`` code of each row left out because its station
    has no coordinates.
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
        elevation=receiver_elevation(joined)[found],
    )
    return rays, lost


def _mean_height(rays: list[pd.DataFrame], max_station_distance: float) -> float:
    """The mean elevation (m) of the sensors of the ``rays`` (`_station_rays()`)
    of at most ``max_station_distance`` (m), each once; NaN if none is known."""
    names = ["network", "station", "elevation"]
    near = [r.loc[r["distance"] <= max_station_distance, names] for r in rays]
    return float(pd.concat(near).drop_duplicates()["elevation"].mean())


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
    names = [c for c in cols if not c.endswith("_level")]
    if takeoff_uncertainty is not None:
        names.remove("takeoff_angle_uncertainty")

    def where(k: int) -> str:
        pick = picks.iloc[k]
        return f"at {pick['network']}.{pick['station']} of event {pick['event_id']}"

    _check_columns("arrivals", merged, names, where)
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
    key = code_text(sp_ratios["event_id"], "sp_ratios.event_id").to_numpy(dtype=object)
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
            **{
                name: code_text(sp_ratios[name], f"sp_ratios.{name}").to_numpy()[ok]
                for name in ("network", "station")
            },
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
    max_station_distance: float = math.inf,
    bottom: float | None = None,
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
    (`seis.core.stations.StationLookup`), and the receivers up to
    ``max_station_distance`` (m) give the mean `Inputs.height`; observations at
    stations without coordinates are left out with one `MissingStationWarning`.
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
    to 180 degrees, of any P arrival, whether HASH uses it or not.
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
    parts = [pol.assign(_kind=0, pick_id=pol["resource_id"])]
    if sp is not None:
        parts.append(sp.assign(_kind=1, pick_id=""))
    height = _mean_height(parts, max_station_distance) if use_tables else math.nan
    columns = ["event", "_kind", *OBSERVATION_COLUMNS]
    obs = pd.concat([p[columns] for p in parts], ignore_index=True)
    order = np.lexsort((obs["_kind"].to_numpy(), obs["event"].to_numpy()))
    obs = obs.iloc[order].reset_index(drop=True)
    event_offsets = offsets(obs["event"].to_numpy(), len(events))
    observations = pd.DataFrame(
        {
            "azimuth": obs["azimuth"].to_numpy(dtype=np.float64),
            "takeoff": obs["takeoff"].to_numpy(dtype=np.float64),
            "takeoff_sigma": obs["takeoff_sigma"].to_numpy(dtype=np.float64),
            "distance": obs["distance"].to_numpy(dtype=np.float64),
            "polarity": obs["polarity"].to_numpy(dtype=np.int64),
            "impulsive": obs["impulsive"].to_numpy(dtype=bool),
            "log_sp": obs["log_sp"].to_numpy(dtype=np.float64),
            "pick_id": obs["pick_id"].to_numpy(dtype=object),
        }
    )
    return Inputs(tables, events, observations, event_offsets, height, skipped)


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
        text += f"; S/P ratios {s.n_sp_ratios}"
    return text


def mechanism_rows(
    inputs: Inputs, solutions: pd.DataFrame, notes: Sequence[str] | None = None
) -> pd.DataFrame:
    """
    New ``focal_mechanisms`` rows (`seis.core.tables.new_rows()`) of
    ``solutions`` (`SOLUTION_COLUMNS`): nodal plane 1 is the
    solution, plane 2 its auxiliary plane, and solution 1 becomes the
    event's preferred mechanism. No plane is the preferred one, as polarities
    cannot tell which is the fault. The principal axes are those of the
    solution (without a length, so own fields in objects), and the quality
    grade, probability, number of acceptable mechanisms and misfit of the S/P
    ratios seis's own columns; these, the plane uncertainties and the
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
        **{
            f"{a}_{k}": axes[:, 2 * i + j]
            for i, a in enumerate("tpn")
            for j, k in enumerate(("azimuth", "plunge"))
        },
        quality=s["quality"].astype(str).to_numpy(dtype=object),
        probability=s["probability"].to_numpy(dtype=np.float64),
        n_acceptable=s["n_acceptable"].to_numpy(dtype=np.float64),
        sp_misfit=np.where(s["n_sp_ratios"] > 0, s["sp_misfit"], np.nan),
        azimuthal_gap=s["azimuthal_gap"].to_numpy(dtype=np.float64),
        station_polarity_count=s["n_polarities"].to_numpy(dtype=np.float64),
        misfit=s["misfit"].to_numpy(dtype=np.float64),
        station_distribution_ratio=s["station_distribution_ratio"].to_numpy(
            dtype=np.float64
        ),
        preferred=s["solution"].to_numpy() == 1,
        comments=texts,
    )


#: The columns of a ray in the arrivals table.
RAY_COLUMNS = ["azimuth", "takeoff_angle"]


def _missing_rays(inputs: Inputs, out: dict) -> pd.DataFrame:
    """
    The rows of the arrivals table that lack an azimuth or a takeoff angle and
    whose pick is an observation the engine used: their `RAY_COLUMNS` with what
    is missing from the engine's first trial (``out``), and their ``position``
    among the arrivals of the origin.
    """
    traced = pd.DataFrame(
        {
            "event_id": inputs.events["event_id"].to_numpy()[out["used_event"]],
            "pick_id": inputs.observations["pick_id"].to_numpy()[
                out["used_observation"]
            ],
            "azimuth": out["used_azimuth"],
            "takeoff_angle": out["used_takeoff"],
        }
    )
    arrivals = inputs.tables.arrivals
    origin = ["event_id", "origin_id"]
    arrivals["position"] = arrivals.groupby(origin).cumcount()
    rows = arrivals.loc[_reference_arrivals(inputs.tables).index]
    rows = rows[rows[RAY_COLUMNS].isna().any(axis=1)]
    # (An S/P ratio has no pick. An inner merge keeps the order of the left keys.)
    found = rows.reset_index().merge(
        traced[traced["pick_id"] != ""],
        on=["event_id", "pick_id"],
        suffixes=("", "_traced"),
    )
    for name in RAY_COLUMNS:
        found[name] = found[name].fillna(found[f"{name}_traced"])
    return found.set_index("index")[[*origin, "position", *RAY_COLUMNS]]


def add_rays(result, inputs: Inputs, out: dict):
    """
    ``result`` (`seis.core.tables.output_results()` of ``inputs``) with the rays
    of the engine's first trial (``out``) in the arrivals that have none
    (`_missing_rays()`).
    """
    rays = _missing_rays(inputs, out)
    if rays.empty:
        return result
    if isinstance(result, T.EventTables):
        arrivals = result.arrivals
        arrivals.loc[rays.index, RAY_COLUMNS] = rays[RAY_COLUMNS]
        return result.replace(arrivals=arrivals)
    new: dict = {}
    for event, origin, position, *ray in rays.itertuples(index=False, name=None):
        ray = dict(zip(RAY_COLUMNS, ray, strict=True))
        new.setdefault((event, origin), {})[position] = ray
    # (the lists of the events are the result's own)
    ids = inputs.tables.events["event_id"]
    for event, key in zip(T.events_of(result), ids, strict=True):
        for i, origin in enumerate(event.origins):
            # (of origins that repeat an id, the tables hold the first)
            traced = new.pop((key, id_string(origin.resource_id)), None)
            if traced is None:
                continue
            arrivals = list(origin.arrivals)
            for k, ray in traced.items():
                arrivals[k] = _objects.updated(arrivals[k], ray)
            event.origins[i] = _objects.updated(origin, {"arrivals": arrivals})
    return result


__all__ = [
    "OBSERVATION_COLUMNS",
    "SOLUTION_COLUMNS",
    "Inputs",
    "add_rays",
    "check_sp_ratios",
    "collect",
    "mechanism_rows",
    "models",
]
