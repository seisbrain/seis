"""The warnings of `seis.source` (source parameters and magnitudes).

Every class subclasses `SourceWarning`, and the shared kind of
`seis.core.warnings` it means, if any.
"""

from __future__ import annotations

from seis.core import warnings as aw


class SourceWarning(aw.SeisWarning):
    """Base class of the warnings of `seis.source`."""


class EventSkippedWarning(SourceWarning, aw.EventSkippedWarning):
    """Events left out: no reference origin with a time, position and depth."""


class MissingStationWarning(SourceWarning, aw.MissingStationWarning):
    """Spectra or amplitudes at stations without coordinates, left out."""


class MissingWaveformWarning(SourceWarning):
    """Picked stations without a trace in the stream, left out."""


class SpectrumSkippedWarning(SourceWarning):
    """
    Windows without a spectrum (see `seis.source.SPECTRUM_STATUS`): more
    than a quarter outside the trace, too short, with NaN samples, or
    components that cannot be combined.
    """


class ClippedWarning(SourceWarning):
    """
    Flat-topped (clipped) records left out: at least ``clip_samples``
    samples at their largest or smallest value, or on noisy plateaus near
    it (see `seis.source.clipped_traces()`).
    """


class FitFailedWarning(SourceWarning):
    """
    Spectra without a usable fit (see `seis.source.STATUS`); their rows
    are kept with the status and left out of the event averages.
    """


class EnergyFailedWarning(SourceWarning):
    """
    Fits without a radiated energy (see `seis.source.ENERGY_STATUS`),
    most often because the noise energy is at least the signal energy;
    their energy, Me and apparent stress are NaN and left out of those
    averages, their other parameters kept.
    """


class MagnitudeFailedWarning(SourceWarning):
    """
    Events without a magnitude: no station value passed (no usable fit or
    amplitude).
    """


__all__ = [
    "ClippedWarning",
    "EnergyFailedWarning",
    "EventSkippedWarning",
    "FitFailedWarning",
    "MagnitudeFailedWarning",
    "MissingStationWarning",
    "MissingWaveformWarning",
    "SourceWarning",
    "SpectrumSkippedWarning",
]
