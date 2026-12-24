"""
HypoDD (Waldhauser & Ellsworth, 2000): relocation of events relative to each other
from the double differences of their travel times, and ph2dt, its choice of
differential times.

`relocate()` takes a catalog and gives one back; `ph2dt_differential_times()`
makes the times from its picks. `SCHEDULE` is the default ``schedule`` and
`SETTINGS` has the names and defaults of the rarely used ``settings``.
`seis.locate.hypodd.io` reads and writes HypoDD's own files.
"""

from typing import TYPE_CHECKING

from seis.locate.hypodd import core, io
from seis.locate.hypodd.core import SETTINGS, ph2dt_differential_times, relocate

if TYPE_CHECKING:  # the name below, for type checkers
    from seis.locate.hypodd.core import SCHEDULE as SCHEDULE

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("waldhauser2000", "waldhauser2001")

__all__ = ["SCHEDULE", "SETTINGS", "io", "ph2dt_differential_times", "relocate"]


def __getattr__(name: str):
    # (A new table each time: one that was changed is not the default.)
    if name == "SCHEDULE":
        return core.SCHEDULE.copy()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
