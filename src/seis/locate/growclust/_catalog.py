"""
The size of a catalog and the result rows of `seis.locate.growclust`, on the
shared event tables (`seis.core.tables`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis.core import tables as T
from seis.core._uncertainty import MAD_LEVEL

PROGRAM = "growclust"


def n_events(catalog) -> int:
    """The number of events of a catalog input, without reading them."""
    if T.object_kind(catalog) != "tables":
        return len(T.events_of(catalog))
    if isinstance(catalog, T.EventTables):
        return len(catalog.events)
    events = catalog.get("events")
    return 0 if events is None else len(events)


def _comment(row) -> str:
    return (
        f"GrowClust cluster {row.cluster} with {row.cluster_size} events; "
        f"{row.n_pairs} pairs, {row.n_dt_p} P and {row.n_dt_s} S differential "
        f"times; rms P {row.rms_p:.3f} s, rms S {row.rms_s:.3f} s"
    )


def notes(table: pd.DataFrame) -> pd.DataFrame:
    """New ``events`` rows with a comment on each usable event that was not
    relocated, from a result table of `relocate_tables()`."""
    usable = table[["time", "latitude", "longitude", "depth"]].notna().all(axis=1)
    left = table[usable & ~table["relocated"]]
    return T.new_rows(
        "events",
        PROGRAM,
        event_id=left["event_id"].to_numpy(dtype=object),
        comments=[(f"GrowClust: not relocated ({r})",) for r in left["reason"]],
    )


def origin_rows(table: pd.DataFrame) -> pd.DataFrame:
    """
    Build new ``origins`` rows from a result table of `relocate_tables()`.

    Parameters
    ----------
    table : pandas.DataFrame
        A result table of `seis.locate.growclust.relocate_tables()`.

    Returns
    -------
    pandas.DataFrame
        One ``origins`` row (`seis.core.tables.new_rows()`) per
        relocated row: the location (depth in m below sea level),
        ``depth_type`` "from location", the RMS residual as
        ``standard_error``, the bootstrap MAD uncertainties (horizontal and
        depth in m, time in s; NaN without them), depth and time at the
        confidence level 50 (a MAD is the half-width of the central half of
        the bootstrap locations; a Gaussian's is 0.6745 sigma), horizontal
        without one (the quadrature sum of the east and north MADs, which
        is no percentile of the horizontal offsets), seis's own ``cluster``,
        ``cluster_size``, ``n_dt_p`` and ``n_dt_s``, and a comment with the
        cluster number and size and the pair and differential-time counts
        and residuals. Each becomes its event's preferred origin.
    """
    rows = table[table["relocated"].to_numpy()]
    h = rows["horizontal_uncertainty"].to_numpy(np.float64)
    z = rows["depth_uncertainty"].to_numpy(np.float64)
    t = rows["time_uncertainty"].to_numpy(np.float64)

    def at_mad(x):
        # A median absolute deviation is the half-width of the central 50%.
        return np.where(np.isfinite(x), MAD_LEVEL, np.nan)

    return T.new_rows(
        "origins",
        PROGRAM,
        event_id=rows["event_id"].to_numpy(dtype=object),
        time=rows["time"].to_numpy("datetime64[ns]"),
        latitude=rows["latitude"].to_numpy(np.float64),
        longitude=rows["longitude"].to_numpy(np.float64),
        depth=rows["depth"].to_numpy(np.float64),
        depth_type="from location",
        standard_error=rows["standard_error"].to_numpy(np.float64),
        horizontal_uncertainty=h,
        preferred_description=np.where(
            np.isfinite(h), "horizontal uncertainty", ""
        ).astype(object),
        # (hypot of two MADs: no confidence level)
        depth_uncertainty=z,
        depth_confidence_level=at_mad(z),
        time_uncertainty=t,
        time_confidence_level=at_mad(t),
        **{
            k: rows[k].to_numpy(dtype=np.float64)
            for k in ("cluster", "cluster_size", "n_dt_p", "n_dt_s")
        },
        comments=[_comment(r) for r in rows.itertuples(index=False)],
    )
