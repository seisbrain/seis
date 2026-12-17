"""
Octo: phase association by octree space-time partitioning, based on PyOcto
(Münchmeyer, 2024).

`associate()` groups the P and S picks of a pick table into events,
returned as event tables (`seis.core.EventTables`, which
`seis.core.to_catalog()` makes an ObsPy catalog), ready to be located
(`seis.locate.hypoinverse.locate()`, `seis.locate.nonlinloc.locate()`)
or relocated; `associate_tables()` works on stations in projected
coordinates and `associate_arrays()` on arrays, with the settings and
their defaults in `DEFAULTS`. Everything here is in SI units (m, m/s, s).

PyOcto's own interface, in its km and km/s, is
`seis.associate.octo.compat`: PyOcto scripts run with
``import seis.associate.octo.compat as pyocto``.

```python
import seis.associate.octo as octo
```
"""

from seis.associate.octo import compat
from seis.associate.octo._warnings import (
    MissingStationWarning,
    OctoWarning,
    PickSkippedWarning,
)
from seis.associate.octo.core import (
    DEFAULTS,
    associate,
    associate_arrays,
    associate_tables,
    resolve_model,
    station_projection,
)
from seis.associate.octo.models import (
    StationTables,
    TravelTimeModel,
    TravelTimeTable,
    station_tables,
    travel_time_table,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("munchmeyer2024pyocto",)

__all__ = [
    "DEFAULTS",
    "MissingStationWarning",
    "OctoWarning",
    "PickSkippedWarning",
    "StationTables",
    "TravelTimeModel",
    "TravelTimeTable",
    "associate",
    "associate_arrays",
    "associate_tables",
    "compat",
    "resolve_model",
    "station_projection",
    "station_tables",
    "travel_time_table",
]
