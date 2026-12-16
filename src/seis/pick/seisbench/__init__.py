"""
SeisBench's deep-learning pickers with seis's tables and streams.

SeisBench (Woollam et al., 2022) runs pretrained pickers and detectors
such as PhaseNet and EQTransformer. This module converts what they return:
`picks_table()` makes a pick table of their picks, ready for
`seis.associate.octo.associate()`, `detections_table()` a table of their event
detections, and `annotations()` an seis Stream of their characteristic
functions.
`pick()` and `characteristic()` call the model and convert in one step.
SeisBench is an optional dependency (``pip install 'seis[seisbench]'``),
imported only when `pick()` or `characteristic()` is called; the
conversions need no SeisBench.

```python
import seis.pick.seisbench as asb
```
"""

from seis.pick.seisbench.core import (
    EXTRA_COLUMNS,
    annotations,
    characteristic,
    detections_table,
    pick,
    picks_table,
)

__all__ = [
    "EXTRA_COLUMNS",
    "annotations",
    "characteristic",
    "detections_table",
    "pick",
    "picks_table",
]
