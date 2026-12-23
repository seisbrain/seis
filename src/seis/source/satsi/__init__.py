"""
SATSI stress inversion (Michael; Hardebeck & Michael; pySATSI 0.2.6): the
stress tensor of a group of focal mechanisms, with the directions of the
three principal stresses, their relative size, bootstrap uncertainties and
the nodal planes that are more likely the faults. See `stress_tensor()` for
one group of events of a catalog (ObsPy, pydantic or event tables),
`stress_tensor_arrays()` for plain arrays, and `stress_field()` for many
groups at once, such as the cells of a grid, with a damping between
neighbours.

```python
import seis.source.satsi as satsi
```
"""

from seis.source.satsi.core import (
    DEFAULTS,
    LIMITS,
    MAX_CONDITION_NUMBER,
    stress_field,
    stress_tensor,
    stress_tensor_arrays,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = (
    "michael1984",
    "michael1987",
    "hardebeck2006",
    "skoumal2026pysatsi",
    "vavrycuk2014",
    "lund2007",
    "wahba1983",
)

__all__ = [
    "DEFAULTS",
    "LIMITS",
    "MAX_CONDITION_NUMBER",
    "stress_field",
    "stress_tensor",
    "stress_tensor_arrays",
]
