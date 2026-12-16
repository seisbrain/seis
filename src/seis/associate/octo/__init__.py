"""
Octo: phase association by octree space-time partitioning, based on PyOcto
(Münchmeyer, 2024).

`associate()` groups the P and S picks of a pick table into events,
returned as event tables (`seis.core.EventTables`, which
`seis.core.to_obspy()` makes an ObsPy catalog), ready to be located
(`seis.locate.hypoinverse.locate()`, `seis.locate.nonlinloc.locate()`)
or relocated; `associate_arrays()` and `associate_tables()` work on arrays
and on PyOcto's DataFrames, with the settings and their defaults in
`DEFAULTS`. `OctoAssociator` and the model classes take PyOcto's
arguments, so PyOcto scripts only need
``import seis.associate.octo as pyocto``.

```python
import seis.associate.octo as octo
```
"""

from seis.associate.octo._warnings import (
    MissingStationWarning,
    OctoWarning,
    PickSkippedWarning,
)
from seis.associate.octo.compat import OctoAssociator
from seis.associate.octo.core import (
    DEFAULTS,
    associate,
    associate_arrays,
    associate_tables,
    resolve_model,
    station_projection,
)
from seis.associate.octo.models import (
    StationSpecificVelocityModel1D,
    TravelTimeModel,
    TravelTimeTable,
    VelocityModel0D,
    VelocityModel1D,
    travel_time_table,
)

__all__ = [
    "DEFAULTS",
    "MissingStationWarning",
    "OctoAssociator",
    "OctoWarning",
    "PickSkippedWarning",
    "StationSpecificVelocityModel1D",
    "TravelTimeModel",
    "TravelTimeTable",
    "VelocityModel0D",
    "VelocityModel1D",
    "associate",
    "associate_arrays",
    "associate_tables",
    "resolve_model",
    "station_projection",
    "travel_time_table",
]
