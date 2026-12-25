"""
QSEIS as it is, where `seis.synthetic.qseis` departs from it: for comparisons
with the original.

The band is limited by QSEIS's wavelet, at real frequencies, instead of
``frequency_max``, and the near field is cut as QSEIS does. The wavelet is
then weighted by the undamping of the complex frequencies, so static
displacements come out too large.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from seis._seis import qseis as _qseis
from seis.core._params import Defaults, compiled_names, takes_settings
from seis.core.earth import ModelLike
from seis.synthetic._store import Store
from seis.synthetic.qseis.core import SETTINGS as _SETTINGS
from seis.synthetic.qseis.core import _compute

__all__ = ["compute"]

SETTINGS = Defaults(_SETTINGS | _qseis.LEGACY_DEFAULTS)
"""
The ``settings`` of `compute()`: those of `seis.synthetic.qseis.SETTINGS`, and
``sw_algorithm`` (0 to 4, the number of differential transforms that speed up
the wavenumber integral), ``wavelet_duration`` (samples; None: 4) and
``sample_rate`` (the fineness of the wavenumbers; None: 10).
"""


@compiled_names(max_frequency="frequency_max")
@takes_settings(SETTINGS)
def compute(
    velocity_model: ModelLike,
    *,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float | Sequence,
    duration: float | Sequence | None = None,
    components: Sequence[str] | None = None,
    frequency_max: float | None = None,
    lead: float | None = None,
    settings: Mapping | None = None,
) -> Store:
    """`seis.synthetic.qseis.compute()` as the original program does it. It takes
    no ``frequency_max``, and ``lead`` is by default as long as the wavelet and
    at least half as long. Its ``settings`` have three more:

    - ``sw_algorithm``, default 0: Differential transforms, 0 to 4, that speed up
      the sum over wavenumbers.
    - ``wavelet_duration``, default None: Length (samples) of the wavelet that limits
      the band; None: 4.
    - ``sample_rate``, default None: Fineness of the wavenumbers, relative to
      the largest distance; None: 10.
    """
    return _compute(True, **locals())
