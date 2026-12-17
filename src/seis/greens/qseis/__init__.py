"""
Green's functions of a layered, attenuating half-space by the
reflectivity method of QSEIS (Wang, 1999): `compute()` for the blocks
of a store, `compute_arrays()` for the arrays.

```python
from seis import greens
```
"""

from seis.greens.qseis.core import (
    COMPONENTS,
    DEFAULTS,
    LIMITS,
    MAX_FREQUENCY_TAU,
    compute,
    compute_arrays,
)

__all__ = [
    "COMPONENTS",
    "DEFAULTS",
    "LIMITS",
    "MAX_FREQUENCY_TAU",
    "compute",
    "compute_arrays",
]
