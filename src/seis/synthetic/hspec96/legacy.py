"""
hprep96, hspec96 and hpulse96 as they are, where `seis.synthetic.hspec96`
departs from them: for comparisons with the original.

The FFT isn't padded, the band is cut at ``frequency_max`` without a taper,
the static offset that the following windows leave isn't corrected, and
``xleng`` and the limits of the wavenumbers are the original's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from seis.core._params import compiled_names, takes_settings
from seis.core.earth import ModelLike
from seis.synthetic._store import Store
from seis.synthetic.hspec96.core import SETTINGS, _compute

__all__ = ["compute"]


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
    """`seis.synthetic.hspec96.compute()` as the original programs do it."""
    return _compute(True, **locals())
