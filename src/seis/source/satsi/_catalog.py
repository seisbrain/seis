"""The focal mechanisms of a catalog, one per event."""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis.core import _warn
from seis.core.select import preferred_mechanisms
from seis.core.tables import to_tables
from seis.warnings import EventSkippedWarning

ANGLES = ("strike", "dip", "rake")


def mechanisms(catalog) -> pd.DataFrame:
    """
    The focal mechanism of each event of ``catalog`` (what
    `seis.core.tables.to_tables()` reads; `preferred_mechanisms()`: the
    preferred, else the first), in the order of the events:
    ``event_id``, ``focal_mechanism_id``, ``nodal_plane`` (the preferred
    plane, 1 where none is) and its ``strike``, ``dip`` and ``rake``. Events
    without nodal planes are left out, with a warning.
    """
    tables = to_tables(catalog, need_origin=False, read_picks=False)
    events = tables.events["event_id"].to_numpy()
    rows = preferred_mechanisms(tables).reindex(events)
    second = rows["preferred_plane"].to_numpy() == 2
    out = pd.DataFrame(
        {
            "event_id": events,
            "focal_mechanism_id": rows["resource_id"].to_numpy(),
            "nodal_plane": np.where(second, 2, 1),
        }
        | {
            name: np.where(second, rows[f"{name}_2"], rows[f"{name}_1"])
            for name in ANGLES
        }
    )
    found = np.isfinite(out[list(ANGLES)].to_numpy(dtype=np.float64)).all(axis=1)
    _warn.warn_events(
        EventSkippedWarning,
        "without the nodal planes of a focal mechanism left out",
        events[~found],
    )
    return out[found].reset_index(drop=True)
