"""
hprep96, hspec96 and hpulse96 as they are, where `seis.greens.hspec96`
departs from them: for comparisons with the original.

The FFT isn't padded, the band is cut at ``max_frequency`` without a taper,
the static offset that the following windows leave isn't corrected, and
``xleng`` and the limits of the wavenumbers are the original's.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from seis.greens._store import Store
from seis.greens.hspec96.core import _compute

__all__ = ["compute"]


def compute(
    velocity_model,
    *,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float | Callable | Sequence,
    duration: float | Callable | Sequence | None = None,
    components: Sequence[str] | None = None,
    max_frequency: float | None = None,
    lead: float | None = None,
    settings: Mapping | None = None,
) -> Store:
    """`seis.greens.hspec96.compute()` as the original programs do it."""
    return _compute(True, **locals())
