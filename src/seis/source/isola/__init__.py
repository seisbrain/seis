"""
ISOLA centroid moment tensors (Sokos & Zahradník; ISOLA-BaBoo 2024) from
three-component waveforms: a grid search over trial sources and time
shifts with Green's functions of a 1D model (`seis.greens`), ISOLA
2024's data covariances, the Bayesian posterior of Vackář et al. (2017)
and the Bayesian bootstrap of ISOLA-BaBoo. See `moment_tensors()` for
catalogs (ObsPy, obsplus pydantic or event tables) and
`moment_tensors_arrays()` for plain arrays; `io` reads and writes ISOLA's
own files.

```python
import seis.source.isola as isola
```
"""

from seis.source.isola import io
from seis.source.isola._warnings import (
    EventSkippedWarning,
    IllConditionedWarning,
    IsolaWarning,
    MissingStationWarning,
    MissingWaveformWarning,
    PoorFitWarning,
)
from seis.source.isola.core import (
    DEFAULTS,
    LIMITS,
    MAX_CONDITION_NUMBER,
    MIN_VARIANCE_REDUCTION,
    WINDOW_SAMPLES,
    moment_tensors,
    moment_tensors_arrays,
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = (
    "sokos2008",
    "sokos2013",
    "zahradnik2018isola",
    "zahradnik2025isola2024",
    "zahradnik2026baboo",
    "zahradnik2025isolababoo",
    "vackar2017",
)

__all__ = [
    "DEFAULTS",
    "LIMITS",
    "MAX_CONDITION_NUMBER",
    "MIN_VARIANCE_REDUCTION",
    "WINDOW_SAMPLES",
    "EventSkippedWarning",
    "IllConditionedWarning",
    "IsolaWarning",
    "MissingStationWarning",
    "MissingWaveformWarning",
    "PoorFitWarning",
    "io",
    "moment_tensors",
    "moment_tensors_arrays",
]
