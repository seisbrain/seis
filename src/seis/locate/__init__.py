"""
Earthquake location and relocation.

One subpackage per program, imported by name:

- `seis.locate.hypoinverse` (``hypo``): absolute location in layered
  velocity models.
- `seis.locate.nonlinloc` (``nll``): probabilistic, non-linear location on
  travel-time grids, in 1D or 3D models.
- `seis.locate.growclust` (``grow``): relative relocation by hierarchical
  clustering of differential times.
- `seis.locate.hypodd` (``hdd``): double-difference relative relocation.

`invert_velocity_model()` finds the velocities of a layered model and the
station delays from the arrival times of a catalog, for the programs above.

The relocation programs share their inputs: `events_table()` gives the
starting locations of a catalog as the events table that HypoDD's
``relocate_tables`` takes, `catalog_differential_times()` makes the
differential time table from catalog picks (its columns are in the
[io guide](../user-guide/io.qmd#differential-times)) and
`check_differential_times()` validates one, such as cross-correlation
times of `seis.waveform.correlation_differential_times()`.

```python
import seis.locate.growclust as grow
import seis.locate.hypoinverse as hypo
from seis import examples, locate

ex = examples.load()
located = hypo.locate(ex.catalog, ex.inventory, ex.model)
dt = locate.catalog_differential_times(located)
relocated = grow.relocate(
    located, ex.inventory, ex.model, differential_times=dt, fill_cc=1.0
)
```
"""

from seis import _lazy
from seis.core._relative import (
    catalog_differential_times,
    check_differential_times,
    events_table,
)
from seis.locate._velocity import (
    VELOCITY_DEFAULTS,
    VELOCITY_LIMITS,
    invert_velocity_model,
)

# The program subpackages, imported on first access (``seis.locate.growclust``).
__getattr__, __dir__ = _lazy.attributes(
    __name__, globals(), modules=("growclust", "hypodd", "hypoinverse", "nonlinloc")
)

__all__ = [
    "VELOCITY_DEFAULTS",
    "VELOCITY_LIMITS",
    "catalog_differential_times",
    "check_differential_times",
    "events_table",
    "invert_velocity_model",
]
