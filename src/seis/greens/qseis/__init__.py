"""
Green's functions of a layered, attenuating half-space by the
reflectivity method of QSEIS (Wang, 1999): `compute()` for a store,
`compute_arrays()` for the arrays, `p_times()` for the first P
arrivals the store's traces start before.

```python
from seis import greens
```
"""

from seis.greens.qseis.core import (
    COMPONENTS,
    DEFAULTS,
    LEAD_PERIODS,
    LIMITS,
    MAX_FREQUENCY_FRACTION,
    MAX_FREQUENCY_TAU,
    MIN_LEAD_PERIODS,
    compute,
    compute_arrays,
    p_times,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("wang1999",)

__all__ = [
    "COMPONENTS",
    "DEFAULTS",
    "LEAD_PERIODS",
    "LIMITS",
    "MAX_FREQUENCY_FRACTION",
    "MAX_FREQUENCY_TAU",
    "MIN_LEAD_PERIODS",
    "compute",
    "compute_arrays",
    "p_times",
]
