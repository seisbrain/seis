"""
HypoDD (Waldhauser & Ellsworth, 2000): relocation of events relative to each other
from the double differences of their travel times, and ph2dt, its choice of
differential times.

`relocate()` takes a catalog; its result has the new ``catalog`` and ``iterations``.
`ph2dt_differential_times()` makes the times from its picks. `SCHEDULE` is the
default ``schedule`` and `SETTINGS` has the names and defaults of the rarely used
``settings``.
`seis.locate.hypodd.io` reads and writes HypoDD's own files.
"""

from seis.locate.hypodd import io
from seis.locate.hypodd.core import (
    SCHEDULE,
    SETTINGS,
    ph2dt_differential_times,
    relocate,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("waldhauser2000", "waldhauser2001")

__all__ = ["SCHEDULE", "SETTINGS", "io", "ph2dt_differential_times", "relocate"]
