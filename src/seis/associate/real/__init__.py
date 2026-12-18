"""
REAL: Rapid Earthquake Association and Location (Zhang et al., 2019).

`associate()` groups the P and S picks of a pick table into events by
REAL's grid search around each initiating P pick, and refines their
locations by simulated annealing, returned as event tables
(`seis.core.EventTables`, which `seis.core.to_catalog()` makes an ObsPy
catalog), ready to be located or relocated; `associate_tables()` works on
a station table and `associate_arrays()` on arrays, with the settings and
their defaults in `DEFAULTS`. Travel times come from constant velocities or
a travel-time table (`travel_time_table()`, or REAL's own file through
`seis.associate.real.io`). Everything here is in SI units (m, m/s, s).

REAL's own interface, its command-line options and files, is
`seis.associate.real.compat`; its files are read and written by
`seis.associate.real.io`.

```python
import seis.associate.real as real
```
"""

from seis.associate.real import compat, io
from seis.associate.real._warnings import (
    MissingStationWarning,
    PickSkippedWarning,
    RealWarning,
)
from seis.associate.real.core import (
    DEFAULTS,
    LIMITS,
    associate,
    associate_arrays,
    associate_tables,
    travel_time_table,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("zhang2019real",)

__all__ = [
    "DEFAULTS",
    "LIMITS",
    "MissingStationWarning",
    "PickSkippedWarning",
    "RealWarning",
    "associate",
    "associate_arrays",
    "associate_tables",
    "compat",
    "io",
    "travel_time_table",
]
