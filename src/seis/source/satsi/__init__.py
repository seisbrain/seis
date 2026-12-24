"""
SATSI stress inversion (Michael; Hardebeck & Michael; pySATSI 0.2.6): the
stress tensor of a group of focal mechanisms, `stress_tensor()`, or of many
groups at once, such as the cells of a grid, `stress_field()`.

```python
import seis.source.satsi as satsi
```
"""

from seis.source.satsi.core import SETTINGS, stress_field, stress_tensor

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

__all__ = ["SETTINGS", "stress_field", "stress_tensor"]
