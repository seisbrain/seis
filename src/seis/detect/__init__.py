"""
Detection of earthquakes that look like known ones, after Detex.

Earthquakes that are near each other and slip alike give nearly the same
records at a station. A subspace detector has the few waveforms that the
records of such a group are made of, and looks for them in continuous
records, where it finds earthquakes far too small to be picked.

- `make_detectors()` groups the events of a catalog at each station and makes
  a detector of each group.
- `set_thresholds()` sets their thresholds from a rate of false alarms.
- `scan()` runs them over records of any length: the detections of each
  station, with magnitudes.
- `associate()` joins those of several stations into events with origins,
  picks and magnitudes, which the other programs take.
- `statistic_arrays()` is the statistic alone, on arrays.

```python
from seis import detect, examples

ex, before = examples.make_swarm(), examples.make_swarm(1, 0)
detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
detectors = detect.set_thresholds(detectors, before.waveforms)
detections = detect.scan(ex.waveforms, detectors)
catalog = detect.associate(detections, detectors, min_stations=3)
```
"""

from ._associate import associate as associate
from ._detectors import Detectors as Detectors
from ._detectors import make_detectors as make_detectors
from ._scan import scan as scan
from ._scan import statistic_arrays as statistic_arrays
from ._threshold import set_thresholds as set_thresholds

#: What to cite for these detectors (`seis.citations`).
__cite__ = ("harris2006", "chambers2015")

__all__ = [
    "Detectors",
    "associate",
    "make_detectors",
    "scan",
    "set_thresholds",
    "statistic_arrays",
]
