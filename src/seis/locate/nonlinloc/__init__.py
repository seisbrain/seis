"""
NonLinLoc (Lomax) probabilistic, non-linear earthquake location, computed
by the Rust rewrite: travel-time grids (Vel2Grid, Grid2Time with
Podvin-Lecomte or fast-marching solvers), location (NLLoc oct-tree and grid
search) and NonLinLoc file formats (`io`). See `locate()` for catalogs,
`locate_arrays()` for plain arrays. Grids are xarray objects
(`seis.core.grid`) and projections `seis.core.proj.Projection`.
"""

from seis.locate.nonlinloc import io
from seis.locate.nonlinloc._warnings import (
    DuplicatePickWarning,
    EventSkippedWarning,
    GridFailedWarning,
    LocationFailedWarning,
    MissingStationWarning,
    NonLinLocWarning,
    PickSkippedWarning,
    SearchEdgeWarning,
)
from seis.locate.nonlinloc.core import (
    DEFAULTS,
    DROP_REASONS,
    IGNORE_REASONS,
    LIMITS,
    REASONS,
    STATUS,
    locate,
    locate_arrays,
    pdf_grid,
    travel_time_angle_grids,
    travel_time_grids,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("lomax2000", "lomax2014")

__all__ = [
    "DEFAULTS",
    "DROP_REASONS",
    "IGNORE_REASONS",
    "LIMITS",
    "REASONS",
    "STATUS",
    "DuplicatePickWarning",
    "EventSkippedWarning",
    "GridFailedWarning",
    "LocationFailedWarning",
    "MissingStationWarning",
    "NonLinLocWarning",
    "PickSkippedWarning",
    "SearchEdgeWarning",
    "io",
    "locate",
    "locate_arrays",
    "pdf_grid",
    "travel_time_angle_grids",
    "travel_time_grids",
]
