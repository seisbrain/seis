"""
Earthquake source parameters and magnitudes.

Displacement spectra of P or S windows (`spectra()`), fits of a source
model with whole-path attenuation (Brune's by default, or any shape of
`source_spectrum()`) and their source parameters (`fit_spectra()`:
Mw, fc, t*, M0, radius, stress drop, radiated energy, Me, apparent
stress), event averages (`source_parameters()`) written to catalogs as
``Mw`` and ``Me`` magnitudes (`spectral_magnitudes()`), peak ground
motion (`peak_ground_motion()`, `horizontal_peaks()`), and local
magnitudes from Wood-Anderson amplitudes (`wood_anderson()`,
`local_magnitudes()`), flat-topped (clipped) records
(`clipped_traces()`), the Kagan angle between focal mechanisms
(`kagan_angle()`), the moment tensor of a double couple
(`double_couple_tensor()`) and the decomposition of moment tensors
(`decompose_moment_tensor()`). The spectral method follows SourceSpec (Satriano,
2025). Every quantity is in SI base units.

`seis.source.hash` (``hash``) gives focal mechanisms, `seis.source.isola`
(``isola``) moment tensors, and `seis.source.satsi` (``satsi``) the stress
behind groups of mechanisms.

```python
from seis import source
```
"""

from typing import TYPE_CHECKING

from seis import _lazy

if TYPE_CHECKING:  # the lazy names below, for type checkers
    from seis.source.core import (
        ENERGY_STATUS,
        SETTINGS,
        STATUS,
        clipped_traces,
        decompose_moment_tensor,
        double_couple_tensor,
        energy_magnitude,
        fit_spectra,
        horizontal_peaks,
        kagan_angle,
        local_magnitude,
        local_magnitudes,
        moment_magnitude,
        peak_ground_motion,
        radiation_pattern,
        seismic_moment,
        source_parameters,
        source_spectrum,
        spectra,
        spectral_magnitudes,
        wood_anderson,
    )

__all__ = [
    "ENERGY_STATUS",
    "SETTINGS",
    "STATUS",
    "clipped_traces",
    "decompose_moment_tensor",
    "double_couple_tensor",
    "energy_magnitude",
    "fit_spectra",
    "horizontal_peaks",
    "kagan_angle",
    "local_magnitude",
    "local_magnitudes",
    "moment_magnitude",
    "peak_ground_motion",
    "radiation_pattern",
    "seismic_moment",
    "source_parameters",
    "source_spectrum",
    "spectra",
    "spectral_magnitudes",
    "wood_anderson",
]

# The functions, and the program subpackages (``seis.source.hash``), are imported
# on first access: the functions take ObsPy's traces, the programs do not.
__getattr__, __dir__ = _lazy.attributes(
    __name__,
    globals(),
    modules=("core", "hash", "isola", "satsi"),
    names=dict.fromkeys(__all__, "seis.source.core"),
)
