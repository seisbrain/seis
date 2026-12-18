"""The warnings of `seis.source.isola` (ISOLA moment tensors).

Every class subclasses `IsolaWarning`, and the shared kind of
`seis.core.warnings` it means, if any.
"""

from __future__ import annotations

from seis.core import warnings as aw


class IsolaWarning(aw.SeisWarning):
    """Base class of the warnings of `seis.source.isola`."""


class EventSkippedWarning(IsolaWarning, aw.EventSkippedWarning):
    """
    Events left out: no reference origin with a time, position and depth,
    no usable station, or an inversion that failed (the reason is given).
    """


class MissingStationWarning(IsolaWarning, aw.MissingStationWarning):
    """Stations of the stream or of ``station_settings`` without coordinates."""


class MissingWaveformWarning(IsolaWarning):
    """
    Stations without three components (Z, N, E) at one sampling rate that
    cover the window (and, for ``covariance="noise"``, the noise before
    it), left out.
    """


class IllConditionedWarning(IsolaWarning):
    """
    Solutions whose Gram matrix has a condition number above
    ``max_condition_number``: the stations constrain some elements of the
    tensor poorly (ISOLA's CN).
    """


class PoorFitWarning(IsolaWarning):
    """Solutions whose variance reduction is below ``min_variance_reduction``."""


__all__ = [
    "EventSkippedWarning",
    "IllConditionedWarning",
    "IsolaWarning",
    "MissingStationWarning",
    "MissingWaveformWarning",
    "PoorFitWarning",
]
