"""The warnings of `seis.pick` (the pickers).

Every class subclasses `PickWarning`, and the shared kind of
`seis.core.warnings` it means, if any.
"""

from __future__ import annotations

from seis.core import warnings as aw


class PickWarning(aw.SeisWarning):
    """Base class of the warnings of `seis.pick`."""


class PickSkippedWarning(PickWarning, aw.PickSkippedWarning):
    """
    Picks `refine()` leaves unchanged (no trace holds them), and picks
    `polarity()` leaves unchanged (not P picks, no vertical trace holds
    them, or a `POLARITY_STATUS` other than measured).
    """


class PickUncertaintyWarning(PickWarning):
    """
    `polarity()`: most picks are undecidable because of their own time
    uncertainties, which the default would decide (set
    ``pick_uncertainty=``).
    """


class ModelInputWarning(PickWarning):
    """
    `model_pick()`, `model_detection()` and `model_characteristic()`: the
    base of what SeisBench warns about in a stream it annotates, one
    warning per kind and call (the three below).
    """


class ModelDataSkippedWarning(ModelInputWarning):
    """
    Parts of a stream a model does not annotate: fragments shorter than its
    window or misaligned, and overlapping traces of one channel that
    disagree (left out).
    """


class ModelPreprocessingWarning(ModelInputWarning):
    """
    A model's preprocessing adjusted to a trace: a band-pass that reaches
    the trace's Nyquist frequency, applied as a high-pass, or a resampling
    that leaves a single sample.
    """


class ModelComponentsWarning(ModelInputWarning):
    """
    Stations with both 1 and N (or 2 and E) components, which a model takes
    as one instrument; the message lists them (the first
    `seis.core.warnings.MAX_LISTED`). Select one, or pass
    ``flexible_horizontal_components=False``.
    """


class StationSkippedWarning(PickWarning):
    """
    Stations `ar_aic()` leaves out: no vertical and two horizontals at
    the same time, or components of different sampling rates or sample
    times.
    """


__all__ = [
    "ModelComponentsWarning",
    "ModelDataSkippedWarning",
    "ModelInputWarning",
    "ModelPreprocessingWarning",
    "PickSkippedWarning",
    "PickUncertaintyWarning",
    "PickWarning",
    "StationSkippedWarning",
]
