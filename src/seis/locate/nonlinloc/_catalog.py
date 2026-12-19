"""
The catalog side of `seis.locate.nonlinloc.locate()`: the picks of event
tables (`seis.core.tables`) in, origin and arrival rows of the
results out. Catalogs are read and results returned through the shared
event tables, so ObsPy and obsplus pydantic catalogs and event tables are
all accepted.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from seis.core import tables as T
from seis.core import warnings as aw
from seis.core._uncertainty import ONE_SIGMA, standard_deviation
from seis.core.geo import EARTH_RADIUS, metres_to_degrees
from seis.core.grid import station_label
from seis.core.proj import Projection
from seis.core.select import phase_picks, seed_ids
from seis.core.stations import StationLookup, StationsLike, warn_split_positions
from seis.core.times import to_datetime64
from seis.locate import _delays
from seis.locate.nonlinloc._warnings import MissingStationWarning, PickSkippedWarning

PROGRAM = "nonlinloc"

#: Metres per degree of the uncertainties in degrees (ObsPy's
#: ``kilometers2degrees``, a 6371 km sphere).
M_PER_DEG = math.pi * EARTH_RADIUS / 180.0


def collect(tables: T.EventTables, stations: StationsLike, uncertainty: float):
    """
    The usable P and S picks of the events of ``tables``
    (`seis.core.select.phase_picks()`), in event order and, within an
    event, in pick order, with ``event`` (row of ``tables.events``),
    ``label`` (the grid label of its receiver,
    `seis.core.stations.StationLookup`, so a pick keeps its own codes)
    and ``error`` (s): the pick's uncertainty as one standard deviation
    (`seis.core._uncertainty.standard_deviation()` of its confidence
    level) when finite and above 0, ``uncertainty`` when missing or 0.
    Picks without a time, on channels without coordinates or with an
    infinite or negative uncertainty are left out with a warning each.
    Also returns the stations of the grids: a channel table with one row
    per label, the receiver of the label's first pick listed first
    (`grid_stations()`).
    """
    ev = tables.events
    picks = phase_picks(tables, ("P", "S"), arrivals=False)
    picks["event"] = pd.Index(ev["event_id"]).get_indexer(picks["event_id"])
    # to_tables gives every pick an event row
    assert (picks["event"] >= 0).all(), "picks without an event row"
    # Tables given as such may list picks in any order.
    order = np.argsort(picks["event"].to_numpy(), kind="stable")
    picks = picks.iloc[order].reset_index(drop=True)
    timed = picks["time"].notna().to_numpy()
    lookup = StationLookup(stations)
    receiver = lookup.resolve(picks, picks["time"])
    # a receiver with a NaN latitude has no coordinates
    found = np.append(lookup.channels["latitude"].notna(), False)[receiver]
    # the shared rule (seis.core.select.derived_uncertainty) as one sigma:
    # NaN (not given) and 0 take the default; an infinite or negative value
    # (which an invalid bound always gives) is an error of the pick
    unc = standard_deviation(
        picks["derived_uncertainty"].to_numpy(dtype=np.float64),
        picks["confidence_level"].to_numpy(dtype=np.float64),
    )
    bad = ~np.isnan(unc) & ~(np.isfinite(unc) & (unc >= 0))
    untimed = picks.loc[~timed, "resource_id"].tolist()
    aw.warn_events(
        PickSkippedWarning,
        "without a time left out",
        untimed,
        noun="pick(s)",
        count=len(untimed),
    )
    lost = seed_ids(picks[timed & ~found]).tolist()
    aw.warn_events(
        MissingStationWarning,
        "on channels without coordinates left out",
        lost,
        noun="pick(s)",
        count=len(lost),
    )
    # each with its uncertainty as given, and its level
    rows = timed & found & bad
    invalid = [
        f"{r} ({u})" if np.isnan(lv) else f"{r} ({u} at {lv} %)"
        for r, u, lv in zip(
            picks.loc[rows, "resource_id"],
            picks.loc[rows, "derived_uncertainty"],
            picks.loc[rows, "confidence_level"].to_numpy(dtype=np.float64),
            strict=True,
        )
    ]
    aw.warn_events(
        PickSkippedWarning,
        "with an infinite or negative time uncertainty left out",
        invalid,
        noun="pick(s)",
        count=len(invalid),
    )
    use = timed & found & ~bad
    picks = picks[use].reset_index(drop=True)
    unc = unc[use]
    picks["error"] = np.where(unc > 0, unc, uncertainty)
    picks["receiver"] = receiver[use]
    return picks, grid_stations(lookup.channels, picks)


def grid_stations(channels: pd.DataFrame, picks: pd.DataFrame) -> pd.DataFrame:
    """
    The channel table of the travel-time grids: every row of ``channels``,
    the receiver of each label's (``NET_STA_LOC``) first pick listed first,
    so that it is the label's grid source; the other rows size the grids
    and the search, whichever stations are picked. Sets each pick's
    ``label`` from its ``receiver`` (row of ``channels``); a label whose
    picks have receivers at different positions gives one
    `seis.core.warnings.StationPositionWarning`.
    """
    used = channels.iloc[picks["receiver"].to_numpy(dtype=np.int64)]
    picks["label"] = [
        station_label(n, s, loc)
        for n, s, loc in zip(
            used["network"], used["station"], used["location"], strict=True
        )
    ]
    warn_split_positions(picks["label"].to_numpy(dtype=object), used, "grid label")
    first = np.unique(picks["receiver"].to_numpy(dtype=np.int64))
    order = np.concatenate(
        [
            picks["receiver"].drop_duplicates().to_numpy(dtype=np.int64),
            np.setdiff1d(np.arange(len(channels)), first),
        ]
    )
    return channels.iloc[order].reset_index(drop=True)


def label_delays(
    delays: dict[tuple[str, str], float], channels: pd.DataFrame, labels
) -> list[tuple[str, str, float]]:
    """
    Station delays keyed by station code or ``NET.STA``
    (`seis.locate._delays.check_delays()`) as NLLoc's ``LOCDELAY``
    entries of the grid ``labels`` (``NET_STA_LOC``) the picks use, every
    label of a station getting its delay. The keys are checked against
    every channel of ``channels`` (`seis.locate._delays.station_delays()`),
    so a station without picks in this call is no error.
    """
    by_station = _delays.station_delays(
        delays, channels["network"], channels["station"]
    )
    rows = channels.loc[:, ["network", "station", "location"]].drop_duplicates()
    used = set(labels)
    out = []
    for net, sta, loc in rows.itertuples(index=False):
        label = station_label(net, sta, loc)
        if label not in used:
            continue
        used.discard(label)  # one entry per label, though epochs repeat it
        out += [
            (label, phase, value)
            for (n, s, phase), value in by_station.items()
            if (n, s) == (net, sta)
        ]
    return out


def result_rows(
    tables: T.EventTables,
    picks: pd.DataFrame,
    order: np.ndarray,
    res: dict,
    projection: Projection,
    located: np.ndarray,
) -> dict[str, pd.DataFrame]:
    """
    New ``origins`` and ``arrivals`` rows (`seis.core.tables.new_rows()`)
    of the ``located`` events of ``res``, the result of
    `seis.locate.nonlinloc.locate_arrays()` for rows ``order`` of
    ``tables.events`` and the picks of `collect()`.
    """
    ids = tables.events["event_id"].to_numpy(dtype=object)[order]
    rows = np.flatnonzero(located)
    n = len(rows)
    origin_ids = np.asarray(T.new_ids(PROGRAM, "origin", n), dtype=object)
    # covariance in the east-north frame: the rectangular frame is rotated
    # clockwise by the projection's rotation, and rectangular azimuths are
    # geographic ones plus the rotation
    rot = projection.rotation
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    r2 = np.array([[c, -s], [s, c]])
    cov = res["covariance"][rows]
    h = r2 @ cov[:, :2, :2] @ r2.T
    lat = res["latitude"][rows]
    hypo = res["hypocenter"][rows]
    ce = res["confidence_ellipsoid"][rows]
    ellipse = res["ellipse"][rows]
    has_ce = np.isfinite(ce).all(axis=1)

    def ce_col(values) -> np.ndarray:
        return np.where(has_ce, values, np.nan)

    info = np.asarray(res["search_info"], dtype=object)[rows]
    comments = [
        (
            f"NonLinLoc (seis): {info[j]}; prob_max {res['prob_max'][k]:.6g}; "
            f"Vp/Vs {res['vp_vs'][k]:.4g} ({int(res['vp_vs_pairs'][k])} pairs)",
            f"rectangular x {hypo[j, 0]:.1f} y {hypo[j, 1]:.1f} m "
            f"({projection.trans or projection.to_string()})",
        )
        for j, k in enumerate(rows)
    ]
    # arrivals of the located events, in the order of the results
    arrival_row = np.full(len(order), -1, dtype=np.int64)
    arrival_row[rows] = np.arange(n)
    a_event = res["arrival_event"].astype(np.int64)
    keep = located[a_event]
    a_origin = arrival_row[a_event[keep]]
    a_pick = res["arrival_pick"][keep].astype(np.int64)
    used = res["arrival_ignored"][keep] == 0
    delay = res["arrival_delay"][keep]
    net = picks["network"].to_numpy(dtype=object)[a_pick]
    sta = picks["station"].to_numpy(dtype=object)[a_pick]
    stations = pd.DataFrame({"o": a_origin, "n": net, "s": sta}).drop_duplicates()
    hint = picks["phase_hint"].astype(str).to_numpy(dtype=object)[a_pick]
    a_phase = np.where(hint != "", hint, picks["phase"].to_numpy(dtype=object)[a_pick])
    origins = T.new_rows(
        "origins",
        PROGRAM,
        event_id=ids[rows],
        resource_id=origin_ids,
        time=to_datetime64(res["origin_time"][rows]),
        latitude=lat,
        longitude=res["longitude"][rows],
        depth=hypo[:, 2],
        latitude_uncertainty=np.sqrt(np.maximum(h[:, 1, 1], 0.0)) / M_PER_DEG,
        latitude_confidence_level=ONE_SIGMA,
        longitude_uncertainty=np.sqrt(np.maximum(h[:, 0, 0], 0.0))
        / (M_PER_DEG * np.cos(np.radians(lat))),
        longitude_confidence_level=ONE_SIGMA,
        depth_uncertainty=np.sqrt(np.maximum(cov[:, 2, 2], 0.0)),
        depth_confidence_level=ONE_SIGMA,
        min_horizontal_uncertainty=ce_col(ellipse[:, 1]),
        max_horizontal_uncertainty=ce_col(ellipse[:, 2]),
        azimuth_max_horizontal_uncertainty=ce_col((ellipse[:, 0] + 90.0 - rot) % 180.0),
        semi_major_axis_length=ce_col(ce[:, 0]),
        semi_minor_axis_length=ce_col(ce[:, 1]),
        semi_intermediate_axis_length=ce_col(ce[:, 2]),
        major_axis_plunge=ce_col(ce[:, 3]),
        major_axis_azimuth=ce_col((ce[:, 4] - rot) % 360.0),
        major_axis_rotation=ce_col(ce[:, 5]),
        preferred_description=np.where(has_ce, "confidence ellipsoid", "").astype(
            object
        ),
        confidence_level=ce_col(np.full(n, ONE_SIGMA)),
        associated_phase_count=res["associated_phase_count"][rows].astype(np.float64),
        used_phase_count=res["used_phase_count"][rows].astype(np.float64),
        associated_station_count=np.bincount(
            stations["o"].to_numpy(dtype=np.int64), minlength=n
        ).astype(np.float64),
        used_station_count=res["used_station_count"][rows].astype(np.float64),
        standard_error=res["rms"][rows],
        azimuthal_gap=res["azimuthal_gap"][rows],
        secondary_azimuthal_gap=res["secondary_azimuthal_gap"][rows],
        minimum_distance=metres_to_degrees(res["minimum_distance"][rows]),
        maximum_distance=metres_to_degrees(res["maximum_distance"][rows]),
        median_distance=metres_to_degrees(res["median_distance"][rows]),
        comments=comments,
    )
    arrivals = T.new_rows(
        "arrivals",
        PROGRAM,
        event_id=ids[rows][a_origin],
        origin_id=origin_ids[a_origin],
        pick_id=picks["resource_id"].to_numpy(dtype=object)[a_pick],
        phase=a_phase,
        time_residual=res["arrival_residual"][keep],
        time_weight=np.where(used, res["arrival_weight"][keep], 0.0),
        distance=metres_to_degrees(res["arrival_distance"][keep]),
        azimuth=res["arrival_azimuth"][keep],
        takeoff_angle=res["arrival_takeoff_angle"][keep],
        takeoff_azimuth=res["arrival_ray_azimuth"][keep],
        time_correction=np.where(delay != 0.0, delay, np.nan),
    )
    return {"origins": origins, "arrivals": arrivals}


__all__ = ["M_PER_DEG", "PROGRAM", "collect", "result_rows"]
