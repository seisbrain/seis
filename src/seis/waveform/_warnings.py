"""Warnings of `seis.waveform`."""

from seis.core import warnings as aw


class WaveformWarning(aw.SeisWarning):
    """Base class of the warnings of `seis.waveform`."""


class MissingWaveformWarning(WaveformWarning, aw.PickSkippedWarning):
    """
    Pick pairs not measured for lack of usable waveforms: no trace of the
    channels asked for at one of the events, a window outside its trace,
    traces of different sampling rates, or non-finite samples. The pairs
    are left out of the differential times; the event's other pairs are
    kept.
    """


class DvvWarning(WaveformWarning):
    """
    Current traces without a dv/v measurement (see
    `seis.waveform.DVV_STATUS`): non-finite samples, a trace constant in
    the lag window or not matching the reference, too few usable windows,
    a best stretch at the edge of the search or no positive correlation.
    Their rows stay in the table, NaN, with their ``status``.
    """


class CycleSkippingWarning(WaveformWarning):
    """
    A WCC search bound wide enough to reach a correlation peak a whole
    period away (cycle skipping): ``max_dvv`` times the largest central lag
    of the windows exceeds half a period at the reference's dominant
    frequency (see `seis.waveform.wcc()`). The measurement is made as
    asked; a lower ``max_dvv``, or the default, avoids the risk.
    """


class MissingWindowWarning(WaveformWarning):
    """
    Traces left out of `seis.waveform.trim_to()`: without a pick of the
    phase in their time span, with picks of more than one event in it, or
    with a window that reaches beyond their data.
    """


__all__ = [
    "CycleSkippingWarning",
    "DvvWarning",
    "MissingWaveformWarning",
    "MissingWindowWarning",
    "WaveformWarning",
]
