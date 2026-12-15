"""
The catalog side of :func:`aseis.nonlinloc.locate`: the picks of event
tables (:mod:`aseis.core.tables`) in, origin and arrival rows of the
results out. Catalogs are read and results returned through the shared
event tables, so ObsPy and obsplus pydantic catalogs and event tables are
all accepted.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from obspy.geodetics import kilometers2degrees

from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.geo import EARTH_RADIUS_KM
from aseis.core.grid import station_label
from aseis.core.proj import Projection
from aseis.core.select import NSLC, join_stations, phase_picks, seed_ids
from aseis.core.stations import StationsLike
from aseis.core.times import to_datetime64
from aseis.nonlinloc._warnings import MissingStationWarning, PickSkippedWarning

PROGRAM = "nonlinloc"

#: Kilometres per degree of the arrival and quality distances (ObsPy's
#: ``kilometers2degrees``, a 6371 km sphere).
KM_PER_DEG = math.pi * EARTH_RADIUS_KM / 180.0


def collect(tables: T.EventTables, stations: StationsLike, uncertainty: float):
    """
    The usable P and S picks of the events of ``tables``
    (:func:`aseis.core.select.phase_picks`), in event order and, within an
    event, in pick order, with ``event`` (row of ``tables.events``),
    ``label`` (the station's grid label) and ``error`` (s): the pick's
    uncertainty when finite and above 0, ``uncertainty`` when missing or
    0. Picks without a time, on channels without coordinates or with an
    infinite or negative uncertainty are left out with a warning each.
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
    joined = join_stations(picks[list(NSLC)], stations, how="left")
    found = joined["latitude"].notna().to_numpy()
    # the shared rule (aseis.core.select.derived_uncertainty): NaN (not
    # given) and 0 take the default; an infinite or negative value (which an
    # invalid bound always gives) is an error of the pick
    unc = picks["derived_uncertainty"].to_numpy(dtype=np.float64)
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
    invalid = [
        f"{r} ({u})"
        for r, u in zip(
            picks.loc[timed & found & bad, "resource_id"],
            unc[timed & found & bad],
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
    picks["label"] = [
        station_label(n, s, loc)
        for n, s, loc in zip(
            picks["network"], picks["station"], picks["location"], strict=True
        )
    ]
    return picks


def result_rows(
    tables: T.EventTables,
    picks: pd.DataFrame,
    order: np.ndarray,
    res: dict,
    projection: Projection,
    located: np.ndarray,
) -> dict[str, pd.DataFrame]:
    """
    New ``origins`` and ``arrivals`` rows (:func:`aseis.core.tables.new_rows`)
    of the ``located`` events of ``res``, the result of
    :func:`aseis.nonlinloc.locate_arrays` for rows ``order`` of
    ``tables.events`` and the picks of :func:`collect`.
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
            f"NonLinLoc (aseis): {info[j]}; prob_max {res['prob_max'][k]:.6g}; "
            f"Vp/Vs {res['vp_vs'][k]:.4g} ({int(res['vp_vs_pairs'][k])} pairs)",
            f"rectangular x {hypo[j, 0]:.4f} y {hypo[j, 1]:.4f} km "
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
        depth=hypo[:, 2] * 1000.0,
        latitude_uncertainty=np.sqrt(np.maximum(h[:, 1, 1], 0.0)) / KM_PER_DEG,
        longitude_uncertainty=np.sqrt(np.maximum(h[:, 0, 0], 0.0))
        / (KM_PER_DEG * np.cos(np.radians(lat))),
        depth_uncertainty=1000.0 * np.sqrt(np.maximum(cov[:, 2, 2], 0.0)),
        depth_confidence_level=68.3,
        min_horizontal_uncertainty=ce_col(1000.0 * ellipse[:, 1]),
        max_horizontal_uncertainty=ce_col(1000.0 * ellipse[:, 2]),
        azimuth_max_horizontal_uncertainty=ce_col((ellipse[:, 0] + 90.0 - rot) % 180.0),
        semi_major_axis_length=ce_col(1000.0 * ce[:, 0]),
        semi_minor_axis_length=ce_col(1000.0 * ce[:, 1]),
        semi_intermediate_axis_length=ce_col(1000.0 * ce[:, 2]),
        major_axis_plunge=ce_col(ce[:, 3]),
        major_axis_azimuth=ce_col((ce[:, 4] - rot) % 360.0),
        major_axis_rotation=ce_col(ce[:, 5]),
        preferred_description=np.where(has_ce, "confidence ellipsoid", "").astype(
            object
        ),
        confidence_level=ce_col(np.full(n, 68.3)),
        associated_phase_count=res["associated_phase_count"][rows].astype(np.float64),
        used_phase_count=res["used_phase_count"][rows].astype(np.float64),
        associated_station_count=np.bincount(
            stations["o"].to_numpy(dtype=np.int64), minlength=n
        ).astype(np.float64),
        used_station_count=res["used_station_count"][rows].astype(np.float64),
        standard_error=res["rms"][rows],
        azimuthal_gap=res["azimuthal_gap"][rows],
        secondary_azimuthal_gap=res["secondary_azimuthal_gap"][rows],
        minimum_distance=kilometers2degrees(res["minimum_distance"][rows]),
        maximum_distance=kilometers2degrees(res["maximum_distance"][rows]),
        median_distance=kilometers2degrees(res["median_distance"][rows]),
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
        distance=kilometers2degrees(res["arrival_distance"][keep]),
        azimuth=res["arrival_azimuth"][keep],
        takeoff_angle=res["arrival_takeoff_angle"][keep],
        time_correction=np.where(delay != 0.0, delay, np.nan),
    )
    return {"origins": origins, "arrivals": arrivals}


__all__ = ["KM_PER_DEG", "PROGRAM", "collect", "result_rows"]
