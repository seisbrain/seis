"""
NonLinLoc (Lomax) probabilistic, non-linear earthquake location, computed
by the Rust rewrite: travel-time grids (Vel2Grid, Grid2Time with
Podvin-Lecomte or fast-marching solvers), location (NLLoc oct-tree and grid
search) and NonLinLoc file formats. See `locate()` for catalogs,
`locate_arrays()` for plain arrays. Grids are xarray objects
(`seis.core.grid`) and projections `seis.core.proj.Projection`.
"""

from seis.locate.nonlinloc._files import (
    CONTROL_FIELDS,
    control_inputs,
    format_control,
    format_grid_header,
    obs_inputs,
    parse_control,
    parse_grid_header,
    parse_hyp,
    parse_obs,
    read_scatter,
    write_obs,
    write_scatter,
)
from seis.locate.nonlinloc._warnings import (
    DuplicatePickWarning,
    EventSkippedWarning,
    GridFailedWarning,
    LocationFailedWarning,
    MissingStationWarning,
    NonLinLocWarning,
    PickSkippedWarning,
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

__all__ = [
    "CONTROL_FIELDS",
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
    "control_inputs",
    "format_control",
    "format_grid_header",
    "locate",
    "locate_arrays",
    "obs_inputs",
    "parse_control",
    "parse_grid_header",
    "parse_hyp",
    "parse_obs",
    "pdf_grid",
    "read_scatter",
    "travel_time_angle_grids",
    "travel_time_grids",
    "write_obs",
    "write_scatter",
]
