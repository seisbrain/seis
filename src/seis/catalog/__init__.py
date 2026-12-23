"""
Statistics and declustering of earthquake catalogs, in Rust.

`completeness_magnitude()` estimates the magnitude above which a catalog
has every event, `b_value()` the slope and the level of its
Gutenberg-Richter law from there on, and `b_positive()` the slope from the
differences between successive events. `decluster()` tells main shocks from the
events that belong to them. `fit_etas()` fits a model of background events and
aftershocks, and `simulate_etas()` makes random catalogs of it, such as
forecasts. `event_planes()` finds the plane through the events around each
event, `fault_planes()` the planes that the events lie on, and
`compare_planes()` compares either with focal mechanisms and with a stress.
"""

from seis.catalog._decluster import decluster
from seis.catalog._etas import fit_etas, simulate_etas
from seis.catalog._magnitudes import (
    SETTINGS,
    b_positive,
    b_value,
    completeness_magnitude,
)
from seis.catalog._planes import compare_planes, event_planes, fault_planes

__all__ = [
    "SETTINGS",
    "b_positive",
    "b_value",
    "compare_planes",
    "completeness_magnitude",
    "decluster",
    "event_planes",
    "fault_planes",
    "fit_etas",
    "simulate_etas",
]
