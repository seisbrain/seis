"""
Phase picks: `trigger`, `filterpicker`, `baer` and `ar_aic` find onsets by
their amplitudes, `model_pick` by a deep-learning model. `refine` moves picks to
the onset, `polarity` finds their first motions.

A pick is a row of a table: ``time``, the codes of its channel, ``phase_hint``
and what the picker knows of it. Associators and locators take the table as it
is.
"""

from seis.pick import legacy, weights
from seis.pick._model import model_characteristic, model_detection, model_pick
from seis.pick.core import (
    ar_aic,
    baer,
    characteristic,
    filterpicker,
    polarity,
    refine,
    trigger,
)

__all__ = [
    "ar_aic",
    "baer",
    "characteristic",
    "filterpicker",
    "legacy",
    "model_characteristic",
    "model_detection",
    "model_pick",
    "polarity",
    "refine",
    "trigger",
    "weights",
]
