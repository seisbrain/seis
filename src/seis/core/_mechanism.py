"""
Focal mechanisms: the one of each event of a catalog, and their moment
tensors, in QuakeML's r, t, p order (r up, t south, p east).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from seis._seis import common
from seis.core._warn import skip_events
from seis.core.select import preferred_mechanisms
from seis.core.tables import to_tables


def tensor_from_planes(strike: float, dip: float, rake: float, m0: float) -> np.ndarray:
    """
    The moment tensor (N·m) of a double couple of seismic moment ``m0``
    (N·m), in QuakeML's r, t, p order (Aki and Richards, 2002, box 4.4).
    """
    row = np.array([[strike], [dip], [rake], [m0]], dtype=np.float64)
    return common.double_couples(*row)[0]


ANGLES = ("strike", "dip", "rake")

#: What an event needs to count, and where it is.
PLANES = (
    "the nodal planes (strike_1, dip_1 and rake_1 in the table focal_mechanisms) "
    "of a focal mechanism"
)


def mechanisms(catalog) -> pd.DataFrame:
    """
    The focal mechanism of each event of ``catalog`` (what
    `seis.core.tables.to_tables()` reads; `preferred_mechanisms()`: the
    preferred, else the first), in the order of the events:
    ``event_id``, ``focal_mechanism_id``, ``nodal_plane`` (the preferred
    plane, 1 where none is), its ``strike``, ``dip`` and ``rake``, and
    ``is_either``, whether there are two planes and none is preferred. Events
    without nodal planes are left out, with a warning.
    """
    tables = to_tables(catalog, read_picks=False)
    events = tables.events["event_id"].to_numpy()
    rows = preferred_mechanisms(tables).reindex(events)
    second = rows["preferred_plane"].to_numpy() == 2
    other = rows[[f"{name}_2" for name in ANGLES]].notna().all(axis=1)
    out = pd.DataFrame(
        {
            "event_id": events,
            "focal_mechanism_id": rows["resource_id"].to_numpy(),
            "nodal_plane": 1 + second.astype(np.int64),
            "is_either": (other & ~rows["preferred_plane"].isin([1, 2])).to_numpy(),
        }
        | {
            name: np.where(second, rows[f"{name}_2"], rows[f"{name}_1"])
            for name in ANGLES
        }
    )
    found = np.isfinite(out[list(ANGLES)].to_numpy(dtype=np.float64)).all(axis=1)
    skip_events(f"without {PLANES}", events[~found])
    return out[found].reset_index(drop=True)
