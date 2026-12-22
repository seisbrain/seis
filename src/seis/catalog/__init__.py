"""
Statistics of earthquake catalogs, in Rust.

`completeness_magnitude()` estimates the magnitude above which a catalog
has every event, `b_value()` the slope and the level of its
Gutenberg-Richter law from there on. `b_positive()` takes the slope from
the differences between successive events and needs no completeness
magnitude. Each has an ``*_arrays`` form for numpy arrays of magnitudes.
"""

from seis.catalog._magnitudes import (
    COMPLETENESS_METHODS,
    DEFAULTS,
    b_positive,
    b_positive_arrays,
    b_value,
    b_value_arrays,
    completeness_magnitude,
    completeness_magnitude_arrays,
)

__all__ = [
    "COMPLETENESS_METHODS",
    "DEFAULTS",
    "b_positive",
    "b_positive_arrays",
    "b_value",
    "b_value_arrays",
    "completeness_magnitude",
    "completeness_magnitude_arrays",
]
