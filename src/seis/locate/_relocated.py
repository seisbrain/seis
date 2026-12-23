"""
Result rows shared by the relocation programs (`seis.locate.hypodd`,
`seis.locate.growclust`).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from seis.core import tables as T
from seis.core._keys import keys
from seis.core.geo import gps2dist_azimuth, metres_to_degrees
from seis.core.select import _reference_arrivals, join_stations
from seis.core.stations import StationsLike
from seis.warnings import StationPositionWarning

NSLC = ["network", "station", "location", "channel"]


def carried_arrivals(
    tables: T.EventTables,
    origins: pd.DataFrame,
    stations: StationsLike,
    program: str,
) -> pd.DataFrame:
    """
    New ``arrivals`` rows (`seis.core.tables.new_rows()`) for relocated
    origins.

    Each new origin of ``origins`` (``event_id``, ``resource_id``,
    ``latitude``, ``longitude``; one per event) gets a copy of each arrival
    of its event's reference origin in ``tables`` (the origin the
    relocation started from; several of one pick too, e.g. Pg and Pn), in
    their order: its pick, phase and time weight, with the
    epicentral distance (degrees) and azimuth recomputed from the new
    epicentre to the pick's receiver (`seis.core.select.join_stations()`,
    NaN without coordinates). Take-off angles and residuals are
    left empty: those of the old hypocentre do not hold at the new one.
    """
    arr = _reference_arrivals(tables, one_per_pick=False)
    new = pd.Index(origins["event_id"]).get_indexer(arr["event_id"])
    arr, new = arr[new >= 0], new[new >= 0]
    if not len(arr):
        return T.new_rows("arrivals", program, event_id=np.array([], dtype=object))
    picks = tables.picks
    pick = pd.Index(keys(picks, "event_id", "resource_id")).get_indexer(
        keys(arr, "event_id", "pick_id")
    )
    # (A pick the tables lack gives empty codes, so no coordinates.)
    codes = pd.DataFrame(
        {c: np.append(picks[c].to_numpy(dtype=object), "")[pick] for c in NSLC}
    ).assign(
        time=np.append(
            picks["time"].to_numpy(dtype="datetime64[ns]"),
            np.datetime64("NaT", "ns"),
        )[pick]
    )
    with warnings.catch_warnings():  # (the relocation has named the stations)
        warnings.simplefilter("ignore", StationPositionWarning)
        station = join_stations(codes, stations, how="left")
    distance, azimuth, _ = gps2dist_azimuth(
        origins["latitude"].to_numpy(dtype=np.float64)[new],
        origins["longitude"].to_numpy(dtype=np.float64)[new],
        station["latitude"].to_numpy(dtype=np.float64),
        station["longitude"].to_numpy(dtype=np.float64),
    )
    return T.new_rows(
        "arrivals",
        program,
        event_id=arr["event_id"].to_numpy(dtype=object),
        origin_id=origins["resource_id"].to_numpy(dtype=object)[new],
        pick_id=arr["pick_id"].to_numpy(dtype=object),
        phase=arr["phase"].to_numpy(dtype=object),
        time_weight=arr["time_weight"].to_numpy(dtype=np.float64),
        distance=metres_to_degrees(distance),
        azimuth=azimuth,
    )


def read_arrivals(catalog) -> bool:
    """Whether to read the picks of ``catalog`` (`seis.core.tables.to_tables()`
    ``read_picks``) for `carried_arrivals()`: tables always (they are at
    hand), objects only when an origin has arrivals to carry."""
    if T.object_kind(catalog) == "tables":
        return True
    return any(o.arrivals for e in T.events_of(catalog) for o in e.origins)


__all__ = ["carried_arrivals", "read_arrivals"]
