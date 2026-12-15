"""
NonLinLoc (Lomax) probabilistic, non-linear earthquake location, computed
by the Rust rewrite: travel-time grids (Vel2Grid, Grid2Time with
Podvin-Lecomte or fast-marching solvers), location (NLLoc oct-tree and grid
search) and NonLinLoc file formats. See :func:`locate` for catalogs,
:func:`locate_arrays` for plain arrays. Grids are xarray objects
(:mod:`aseis.core.grid`) and projections :class:`aseis.core.proj.Projection`.
"""

from aseis.nonlinloc._files import (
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
from aseis.nonlinloc._warnings import (
    DuplicatePickWarning,
    EventSkippedWarning,
    GridFailedWarning,
    LocationFailedWarning,
    MissingStationWarning,
    NonLinLocWarning,
    PickSkippedWarning,
)
from aseis.nonlinloc.core import (
    DEFAULTS,
    DROP_REASONS,
    IGNORE_REASONS,
    LIMITS,
    REASONS,
    STATUS,
    locate,
    locate_arrays,
    pdf_grid,
    station_label,
    stream_id,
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
    "station_label",
    "stream_id",
    "travel_time_angle_grids",
    "travel_time_grids",
    "write_obs",
    "write_scatter",
]
