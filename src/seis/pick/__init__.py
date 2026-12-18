"""
Characteristic functions, triggers and phase pickers, computed by the Rust
crate ``seis-pick``: ObsPy's STA/LTA family (classic, recursive, delayed,
carl, Z-detector) with its trigger logic, the Baer-Kradolfer and AR-AIC
pickers, AIC onset refinement, and FilterPicker (Lomax et al., 2012).

Every picker takes an ObsPy Stream and returns a pick table: the columns of
the pick schema (`seis.core.tables.SCHEMAS`) without ``event_id``, plus
`EXTRA_COLUMNS`, ready for association into events. Each has an
``*_arrays`` form, numpy arrays in and a dict of arrays out
(`characteristic_arrays` returns the functions as arrays and
`refine_arrays` one sample per pick); `trigger_onset_arrays` triggers on
a characteristic function already computed. `polarity` adds the
first-motion polarity to picks you already have (Pugh et al., 2016). Traces
and picks run in parallel; results do not depend on the number of threads.

`model_pick`, `model_detection` and `model_characteristic` run the
deep-learning pickers PhaseNet (Zhu & Beroza, 2019) and EQTransformer
(Mousavi et al., 2020) with SeisBench's pretrained weights (Woollam et al.,
2022), without PyTorch, as SeisBench does; `weights` downloads and
describes the weights.
"""

from seis import _lazy
from seis.pick import weights
from seis.pick._model import (
    model_characteristic,
    model_characteristic_arrays,
    model_detection,
    model_detection_arrays,
    model_pick,
    model_pick_arrays,
)
from seis.pick._warnings import (
    ModelComponentsWarning,
    ModelDataSkippedWarning,
    ModelInputWarning,
    ModelPreprocessingWarning,
    PickSkippedWarning,
    PickUncertaintyWarning,
    PickWarning,
    StationSkippedWarning,
)
from seis.pick.core import (
    DEFAULTS,
    EXTRA_COLUMNS,
    METHODS,
    POLARITY_COMMENT,
    POLARITY_METHODS,
    POLARITY_STATUS,
    ar_aic,
    ar_aic_arrays,
    baer,
    baer_arrays,
    characteristic,
    characteristic_arrays,
    empty_picks,
    filterpicker,
    filterpicker_arrays,
    polarity,
    polarity_arrays,
    refine,
    refine_arrays,
    trigger,
    trigger_arrays,
    trigger_onset_arrays,
)

# The program subpackages, imported on first access (``seis.pick.seisbench``).
__getattr__, __dir__ = _lazy.attributes(__name__, globals(), modules=("seisbench",))

__all__ = [
    "DEFAULTS",
    "EXTRA_COLUMNS",
    "METHODS",
    "POLARITY_COMMENT",
    "POLARITY_METHODS",
    "POLARITY_STATUS",
    "ModelComponentsWarning",
    "ModelDataSkippedWarning",
    "ModelInputWarning",
    "ModelPreprocessingWarning",
    "PickSkippedWarning",
    "PickUncertaintyWarning",
    "PickWarning",
    "StationSkippedWarning",
    "ar_aic",
    "ar_aic_arrays",
    "baer",
    "baer_arrays",
    "characteristic",
    "characteristic_arrays",
    "empty_picks",
    "filterpicker",
    "filterpicker_arrays",
    "model_characteristic",
    "model_characteristic_arrays",
    "model_detection",
    "model_detection_arrays",
    "model_pick",
    "model_pick_arrays",
    "polarity",
    "polarity_arrays",
    "refine",
    "refine_arrays",
    "trigger",
    "trigger_arrays",
    "trigger_onset_arrays",
    "weights",
]
