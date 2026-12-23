"""
Statistics and declustering of earthquake catalogs, in Rust.

`completeness_magnitude()` estimates the magnitude above which a catalog
has every event, `b_value()` the slope and the level of its
Gutenberg-Richter law from there on. `b_positive()` takes the slope from
the differences between successive events and needs no completeness
magnitude. Each has an ``*_arrays`` form for numpy arrays of magnitudes.

`decluster_windows()`, `decluster_links()` and
`decluster_nearest_neighbors()` tell main shocks from the events that
belong to them, in a table with one row per event.

`fit_etas()` fits a model of background events and aftershocks, which gives
each event the probability of being one or the other, and `simulate_etas()`
makes random catalogs of it, such as forecasts.

`event_planes()` finds the plane through the events around each event, in a
table with one row per event. `fault_planes()` finds the planes that the events
lie on, their size, and the events of each. `compare_planes()` compares either
with focal mechanisms and with a stress.
"""

from seis.catalog._decluster import (
    decluster_links,
    decluster_nearest_neighbors,
    decluster_windows,
)
from seis.catalog._etas import fit_etas, simulate_etas
from seis.catalog._magnitudes import (
    COMPLETENESS_METHODS,
    DEFAULTS,
    LIMITS,
    b_positive,
    b_positive_arrays,
    b_value,
    b_value_arrays,
    completeness_magnitude,
    completeness_magnitude_arrays,
)
from seis.catalog._planes import compare_planes, event_planes, fault_planes

__all__ = [
    "COMPLETENESS_METHODS",
    "DEFAULTS",
    "LIMITS",
    "b_positive",
    "b_positive_arrays",
    "b_value",
    "b_value_arrays",
    "compare_planes",
    "completeness_magnitude",
    "completeness_magnitude_arrays",
    "decluster_links",
    "decluster_nearest_neighbors",
    "decluster_windows",
    "event_planes",
    "fault_planes",
    "fit_etas",
    "simulate_etas",
]
