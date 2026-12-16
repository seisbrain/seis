"""Warnings of `aseis.waveform`."""

from aseis.core import warnings as aw


class WaveformWarning(aw.AseisWarning):
    """Base class of the warnings of `aseis.waveform`."""


class MissingWaveformWarning(WaveformWarning, aw.PickSkippedWarning):
    """
    Pick pairs not measured for lack of usable waveforms: no trace of the
    channels asked for at one of the events, a window outside its trace,
    traces of different sampling rates, or non-finite samples. The pairs
    are left out of the differential times; the event's other pairs are
    kept.
    """


class UnalignedTraceWarning(WaveformWarning):
    """
    Traces left out of `aseis.waveform.align_picks()`: without a pick of
    the phase in their time span, or with picks of more than one event
    in it.
    """


__all__ = ["MissingWaveformWarning", "UnalignedTraceWarning", "WaveformWarning"]
