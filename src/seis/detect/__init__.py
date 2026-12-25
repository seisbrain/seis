"""
Detection of earthquakes that look like known ones, after Detex.

Earthquakes that are near each other and slip alike give nearly the same
records at a station. A detector has the waveforms of a known event, or the few
that those of a group are made of (a subspace detector), and looks for them in
continuous records, where it finds earthquakes far too small to be picked.

- `make_detectors()` makes a detector of each event of a catalog, or of each
  group of events, at each station.
- `set_thresholds()` gives them the thresholds of a rate of false alarms, from
  records of the noise.
- `scan()` runs them over records of any length: the detections of each
  station, with magnitudes.
- `associate()` joins those of several stations into events with origins,
  picks and magnitudes, and adds the new ones to the catalog.

```python
from seis import detect, examples

ex, before = examples.make_swarm(), examples.make_swarm(1, 0)
detectors = detect.make_detectors(ex.catalog, ex.waveforms, pre=1.0, post=8.0)
detectors = detect.set_thresholds(detectors, before.waveforms)
detections = detect.scan(ex.waveforms, detectors)
catalog = detect.associate(detections, ex.catalog, min_stations=3).catalog
```
"""

from ._associate import associate as associate
from ._detectors import Detectors as Detectors
from ._make import make_detectors as make_detectors
from ._scan import scan as scan
from ._threshold import set_thresholds as set_thresholds

#: What to cite for these detectors (`seis.citations`).
__cite__ = ("harris2006", "chambers2015")

__all__ = [
    "Detectors",
    "associate",
    "make_detectors",
    "scan",
    "set_thresholds",
]
