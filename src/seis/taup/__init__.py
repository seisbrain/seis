"""
Travel times, ray paths and pierce points of seismic phases in spherical 1D
models, as TauP (Crotwell et al., 1999) and ObsPy's port of it compute them.

`travel_times()`, `ray_paths()` and `pierce_points()` take events and
stations; `travel_time_table()` and `travel_time_grids()` give the first
arrivals that other programs take. `seis.taup.io` reads TauP's model files,
and `seis.taup.compat` is ObsPy's ``TauPyModel``, for a depth in km and a
distance in degrees.
"""

from seis import _lazy
from seis.taup.core import (
    pierce_points,
    ray_paths,
    travel_time_grids,
    travel_time_table,
    travel_times,
)

__getattr__, __dir__ = _lazy.attributes(__name__, globals(), modules=("compat", "io"))

# The method (Buland & Chapman), TauP (Crotwell et al.) and ObsPy, whose
# TauP this is a port of.
__cite__ = ("buland1983", "crotwell1999", "krischer2015")

__all__ = [
    "pierce_points",
    "ray_paths",
    "travel_time_grids",
    "travel_time_table",
    "travel_times",
]
