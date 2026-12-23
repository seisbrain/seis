"""
The warnings of seis.

Every warning class of seis is defined here, whichever function gives it::

    import warnings

    import seis.warnings as sw

    warnings.simplefilter("error", sw.SeisWarning)  # every warning of seis
    warnings.simplefilter("ignore", sw.PickSkippedWarning)  # one kind

The class says what a warning is about, its message why. The classes form four
groups, each with a base class to filter it by:

- `SkippedWarning`: input left out; the rest of the run goes on.
- `FailedWarning`: an item without a result.
- `AdjustedWarning`: a value seis replaced or chose.
- `QualityWarning`: a result kept, but suspect, or a risky setting.

A function gives one warning per call for each reason, which counts the items
it is about and names the first 20. To filter the warnings of one program only,
call it inside ``warnings.catch_warnings()``; to filter one reason, give
``warnings.filterwarnings()`` a ``message``.
"""

from __future__ import annotations


class SeisWarning(UserWarning):
    """Base class of every warning of seis."""


# --------------------------------------------------------------------------
# Input left out
# --------------------------------------------------------------------------


class SkippedWarning(SeisWarning):
    """Input left out of a run; the rest of it goes on. Base class of the
    warnings of what is left out."""


class EventSkippedWarning(SkippedWarning):
    """
    Events left out of a run: no usable origin (a time, latitude, longitude
    and depth), no usable picks or stations, or an event a program cannot
    use.
    """


class PickSkippedWarning(SkippedWarning):
    """
    Single picks left out of a run, the rest of their event used: no time,
    an invalid uncertainty, a phase the program does not use, a time outside
    its window, or no trace to measure.
    """


class DuplicatePickWarning(PickSkippedWarning):
    """Picks of the same station and phase in one event, all but one left out."""


class MissingStationWarning(SkippedWarning):
    """
    Data at stations without coordinates, left out: a station that is not
    listed, or whose latitude or longitude is missing.
    """


class MissingWaveformWarning(SkippedWarning):
    """
    Waveforms that were not used, or data left out for lack of them: no record
    of a station or channel, a window outside its record, a channel without a
    code or a clear signal, missing components, records of different sampling
    rates, or samples that are not finite.
    """


class FileSkippedWarning(SkippedWarning):
    """
    Files that were not read or written: they are of a format seis does not
    know, or do not hold what was to be written.
    """


class DataSkippedWarning(SkippedWarning):
    """
    Other data left out: differential times, polarities and amplitude ratios,
    periods of a dispersion curve, phases a model cannot have, or objects of a
    catalog that repeat an id.
    """


# --------------------------------------------------------------------------
# Items without a result
# --------------------------------------------------------------------------


class FailedWarning(SeisWarning):
    """Items without a result; the others have theirs. Base class of the
    warnings of what failed."""


class LocationFailedWarning(FailedWarning):
    """Events a program did not locate or relocate, which keep their origins."""


class FitFailedWarning(FailedWarning):
    """
    Items without a usable fit or measurement: a focal mechanism, a spectrum,
    an energy, a magnitude, a stress or a change of velocity. Where the result is a
    table, its row says why.
    """


# --------------------------------------------------------------------------
# Values replaced or chosen
# --------------------------------------------------------------------------


class AdjustedWarning(SeisWarning):
    """
    A value that seis replaced or chose: a missing elevation taken at sea level,
    the first of several positions of a station, a depth moved into the range of
    a program, a filter that a record's sampling rate limits, or a value that a
    file should not hold, taken as missing.
    """


# --------------------------------------------------------------------------
# Results in doubt, risky settings
# --------------------------------------------------------------------------


class QualityWarning(SeisWarning):
    """Results kept, but suspect, and risky settings. Base class of the
    warnings of quality; the notes of the ``compat`` interfaces are of it."""


class SearchEdgeWarning(QualityWarning):
    """
    Results at an end of what was searched, or outside the velocity model, so
    that the search bounds them instead of the data. Search a larger range, or
    look for what drives them there: a wrong pick, clock, station or velocity
    model.
    """


class PoorFitWarning(QualityWarning):
    """
    Results that the data do not explain or settle: a large misfit, a search
    that stopped early or found a better solution elsewhere, or data that allow
    very different results.
    """


class SuspectPickWarning(QualityWarning):
    """
    P picks after the first motion, whose polarity would be that of a later
    swing (`seis.pick.polarity()`).
    """


class RiskySettingWarning(QualityWarning):
    """
    A setting with which the results can be wrong: a grid too coarse, a window
    or source pulse too short, a search bound too wide, or a relation used
    outside its range. The message says which value would do.
    """


class ResponseWarning(QualityWarning):
    """
    A condition of instrument responses worth knowing about: several
    matching responses, a record that goes on after its channel's response
    changed, extrapolated response lists, polynomial offsets,
    sensitivities that differ from the stages, or a removal whose ``pre_filt``
    left less than the band of the spectra (the message names the channels).
    """


__all__ = [
    "AdjustedWarning",
    "DataSkippedWarning",
    "DuplicatePickWarning",
    "EventSkippedWarning",
    "FailedWarning",
    "FileSkippedWarning",
    "FitFailedWarning",
    "LocationFailedWarning",
    "MissingStationWarning",
    "MissingWaveformWarning",
    "PickSkippedWarning",
    "PoorFitWarning",
    "QualityWarning",
    "ResponseWarning",
    "RiskySettingWarning",
    "SearchEdgeWarning",
    "SeisWarning",
    "SkippedWarning",
    "SuspectPickWarning",
]
