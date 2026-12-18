"""
Travel times, ray parameters, angles, ray paths and pierce points of
seismic phases in spherical 1D models: a Rust port of ObsPy's TauP.

`travel_times()` gives the arrivals of any TauP phase (``P``, ``pP``,
``PcP``, ``PKiKP``, ``Pdiff``, ``P'P'``, ``4kmps``, ...) from a catalog's
events at stations, `travel_times_arrays()` for arrays of source depths and
distances, `ray_paths()` and `pierce_points()` (and their ``_arrays``
forms) the paths of the rays and where they cross the model's
discontinuities, `travel_time_table()` a table of first arrivals by
distance and depth, and `travel_time_grids()` the ``TIME2D`` grids of each
station that NonLinLoc and GrowClust take. The models iasp91, ak135 and PREM are
bundled (`MODELS`); `seis.taup.io` reads TauP's ``.nd`` and ``.tvel`` files.
`seis.taup.compat` is ObsPy's ``TauPyModel`` interface, in its units.

Units are SI: depths in m below sea level (the model's surface),
distances in m along the model's surface, times in s, ray parameters in
s/m, angles in degrees.
"""

from seis import _lazy
from seis.taup._warnings import (
    DepthClampedWarning,
    EventSkippedWarning,
    PhaseSkippedWarning,
    TaupWarning,
)
from seis.taup.core import (
    DEFAULTS,
    LIMITS,
    MODELS,
    PROFILE_DIM,
    is_profile,
    pierce_points,
    pierce_points_arrays,
    ray_paths,
    ray_paths_arrays,
    travel_time_grids,
    travel_time_table,
    travel_times,
    travel_times_arrays,
)

__getattr__, __dir__ = _lazy.attributes(__name__, globals(), modules=("compat", "io"))

# The method (Buland & Chapman), TauP (Crotwell et al.) and ObsPy, whose
# TauP this is a port of.
__cite__ = ("buland1983", "crotwell1999", "krischer2015")

__all__ = [
    "DEFAULTS",
    "LIMITS",
    "MODELS",
    "PROFILE_DIM",
    "DepthClampedWarning",
    "EventSkippedWarning",
    "PhaseSkippedWarning",
    "TaupWarning",
    "is_profile",
    "pierce_points",
    "pierce_points_arrays",
    "ray_paths",
    "ray_paths_arrays",
    "travel_time_grids",
    "travel_time_table",
    "travel_times",
    "travel_times_arrays",
]
