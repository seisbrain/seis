"""The warnings of `aseis.source` (source parameters and magnitudes).

Every class subclasses `SourceWarning`, and the shared kind of
`aseis.core.warnings` it means, if any.
"""

from __future__ import annotations

from aseis.core import warnings as aw


class SourceWarning(aw.AseisWarning):
    """Base class of the warnings of `aseis.source`."""


class EventSkippedWarning(SourceWarning, aw.EventSkippedWarning):
    """Events left out: no reference origin with a time, position and depth."""


class MissingStationWarning(SourceWarning, aw.MissingStationWarning):
    """Spectra or amplitudes at stations without coordinates, left out."""


class MissingWaveformWarning(SourceWarning):
    """Picked stations without a trace in the stream, left out."""


class SpectrumSkippedWarning(SourceWarning):
    """
    Windows without a spectrum (see `aseis.source.SPECTRUM_STATUS`): more
    than a quarter outside the trace, too short, with NaN samples, or
    components that cannot be combined.
    """


class FitFailedWarning(SourceWarning):
    """
    Spectra without a usable fit (see `aseis.source.STATUS`); their rows
    are kept with the status and left out of the event averages.
    """


class MagnitudeFailedWarning(SourceWarning):
    """
    Events without a magnitude: no station value passed (no usable fit or
    amplitude).
    """


__all__ = [
    "EventSkippedWarning",
    "FitFailedWarning",
    "MagnitudeFailedWarning",
    "MissingStationWarning",
    "MissingWaveformWarning",
    "SourceWarning",
    "SpectrumSkippedWarning",
]
