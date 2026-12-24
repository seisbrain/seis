"""
NonLinLoc (Lomax) probabilistic, non-linear earthquake location, computed by
the Rust rewrite: `locate()` for the events, `location_samples()` for the
probability of their places and `travel_time_grids()` for travel times to
reuse. NonLinLoc's files are in `io`, and the original's errors in `legacy`.
"""

from seis.locate.nonlinloc import io, legacy
from seis.locate.nonlinloc.core import (
    SETTINGS,
    locate,
    location_samples,
    travel_time_grids,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("lomax2000", "lomax2014")

__all__ = [
    "SETTINGS",
    "io",
    "legacy",
    "locate",
    "location_samples",
    "travel_time_grids",
]
