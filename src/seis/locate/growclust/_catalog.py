"""
GrowClust's arrays from event, station and differential-time tables, and the
result rows from its arrays.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from seis.core import _warn
from seis.core import tables as T
from seis.core._checks import each, require_columns
from seis.core._keys import keys
from seis.core._relative import (
    DT_OPTIONAL,
    DT_REQUIRED,
    check_differential_times,
    dt_events,
    events_table,
    travel_time_differences,
)
from seis.core._uncertainty import MAD_LEVEL
from seis.core.geo import wrap_longitude
from seis.core.select import PHASE_CODES
from seis.core.stations import at_sea_level, first_channels
from seis.core.times import epoch_seconds
from seis.warnings import (
    DataSkippedWarning,
    LocationFailedWarning,
    MissingStationWarning,
)

PROGRAM = "growclust"
#: Longest differential time (s), GrowClust's ``tdifmax``.
MAX_DT = 30.0


def _correlations(dts: pd.DataFrame, fill_cc: float | None) -> np.ndarray:
    """The correlation of each differential time, ``fill_cc`` where it has
    none (a ``ValueError`` for None)."""
    if "cc" in dts.columns:
        cc = dts["cc"].to_numpy(np.float64)
    else:
        cc = np.full(len(dts), np.nan)
    missing = np.isnan(cc)
    if missing.any():
        if fill_cc is None:
            raise ValueError(
                f"differential times.cc: missing in {missing.sum()} of {len(cc)} "
                "rows: give fill_cc=1.0 to count them as fully correlated (as for "
                "catalog times alone), or fill_cc=0.0 to rank them below measured "
                "ones"
            )
        cc = np.where(missing, fill_cc, cc)
    each("differential times.cc", cc, np.abs(cc) <= 1.0, "must lie in [-1, 1]")
    return cc


def inputs(tables: T.EventTables, channels: pd.DataFrame, differential_times, fill_cc):
    """
    The events with an origin (``event_id``, ``time``, ``latitude``,
    ``longitude``, ``depth``), the channel-table row of each station used,
    and the binding's arrays, whose event and station numbers are rows of
    those two. Work on whole columns: memory in proportion to the number
    of differential times.
    """
    events = events_table(tables)
    located = events["time"].notna() & np.isfinite(
        events[["latitude", "longitude", "depth"]]
    ).all(axis=1)
    _warn.skip_events(
        "without a usable origin (time, latitude, longitude and depth)",
        events["event_id"][~located],
    )
    events = events[located].reset_index(drop=True)
    read = [*DT_REQUIRED, *DT_OPTIONAL]
    require_columns(differential_times, DT_REQUIRED, "differential times", read)
    dts = check_differential_times(differential_times.filter(read))
    dt = travel_time_differences(dts)
    each(
        "differential times.dt",
        dt,
        np.abs(dt) <= MAX_DT,
        f"must be within {MAX_DT:g} s, less its origin_time_correction: take it out",
    )
    cc = _correlations(dts, fill_cc)
    station_keys = keys(dts, "network", "station")
    sites = at_sea_level(first_channels(channels, station_keys)).reset_index(drop=True)
    station = pd.Index(keys(sites, "network", "station")).get_indexer(station_keys)
    lost = dts[station < 0]
    _warn.warn_events(
        MissingStationWarning,
        "without coordinates, their differential times left out",
        lost["network"] + "." + lost["station"],
        noun="station(s)",
    )
    event_1, event_2, known, unknown = dt_events(dts, events["event_id"])
    _warn.warn_events(
        DataSkippedWarning,
        "not in the catalog or without a usable origin, their differential "
        "times left out",
        unknown,
    )
    keep = known & (station >= 0)
    # GrowClust takes a pair in two orders as two pairs, so all are given to it
    # in the order of the catalog.
    dt = np.where(event_1 > event_2, -dt, dt)
    event_1, event_2 = np.minimum(event_1, event_2), np.maximum(event_1, event_2)
    arrays = dict(
        time=np.asarray(epoch_seconds(events["time"].to_numpy()), np.float64),
        latitude=events["latitude"].to_numpy(),
        longitude=events["longitude"].to_numpy(),
        depth=events["depth"].to_numpy(),
        station_latitude=sites["latitude"].to_numpy(np.float64),
        station_longitude=sites["longitude"].to_numpy(np.float64),
        event_1=event_1[keep],
        event_2=event_2[keep],
        station=station[keep].astype(np.int64),
        phase=dts["phase"].map(PHASE_CODES).to_numpy(np.int64)[keep],
        dt=dt[keep],
        cc=cc[keep],
    )
    return events, sites, arrays


def result_rows(
    events: pd.DataFrame, arrays: dict, out: dict, n_events: int, limits: Mapping
) -> dict:
    """
    The new ``origins`` of the relocated ones of ``events``, those in a
    cluster of two or more, and the ``events`` rows with a comment that says
    why another was not, from the binding's event columns ``out``.

    ``n_events`` is the size of the catalog, for the warning, and ``limits``
    the parameters of the run, for the comments. An
    uncertainty is a median absolute deviation, the half-width of the
    central half of the bootstrap locations: confidence level 50. The
    horizontal one has no level, as the hypotenuse of two of them.
    """
    ids = events["event_id"].to_numpy(dtype=object)
    moved = out["cluster_size"] > 1
    ev = pd.DataFrame(out)[moved].reset_index(drop=True)
    ev["longitude"] = wrap_longitude(ev["longitude"])  # (one may cross the date line)
    shift = np.round(ev["time_offset"].to_numpy() * 1e9).astype("timedelta64[ns]")
    horizontal = np.isfinite(ev["mad_h"])
    origins = T.new_rows(
        "origins",
        PROGRAM,
        event_id=ids[moved],
        time=events["time"].to_numpy()[moved] + shift,
        **ev[["latitude", "longitude", "depth"]],
        depth_type="from location",
        standard_error=ev["rms"],
        horizontal_uncertainty=ev["mad_h"],
        preferred_description=np.where(horizontal, "horizontal uncertainty", ""),
        depth_uncertainty=ev["mad_z"],
        depth_confidence_level=ev["mad_z"].where(ev["mad_z"].isna(), MAD_LEVEL),
        time_uncertainty=ev["mad_t"],
        time_confidence_level=ev["mad_t"].where(ev["mad_t"].isna(), MAD_LEVEL),
        **ev[["cluster", "cluster_size", "n_dt_p", "n_dt_s"]],
        comments=[
            f"GrowClust cluster {r.cluster} with {r.cluster_size} events; "
            f"{r.n_pairs} pairs, {r.n_dt_p} P and {r.n_dt_s} S differential times; "
            f"rms P {r.rms_p:.3f} s, rms S {r.rms_s:.3f} s"
            for r in ev.itertuples()
        ],
    )
    used = np.isin(np.arange(len(ids)), [arrays["event_1"], arrays["event_2"]])
    why = np.where(
        used[~moved],
        "no link to another event within the limits distmax={distmax:g} m, "
        "hshiftmax={hshiftmax:g} m, vshiftmax={vshiftmax:g} m, max_rms={max_rms:g} s "
        "and min_obs={min_obs}".format(**limits),
        "no usable differential times",
    )
    _warn.warn_events(
        LocationFailedWarning,
        f"of {n_events} not relocated (the events' comments say which)",
        [f"{n} with {reason}" for reason, n in pd.Series(why).value_counts().items()],
        count=len(why),
    )
    left = T.new_rows(
        "events",
        PROGRAM,
        event_id=ids[~moved],
        comments=[(f"GrowClust: not relocated ({reason})",) for reason in why],
    )
    return {"origins": origins, "events": left}
