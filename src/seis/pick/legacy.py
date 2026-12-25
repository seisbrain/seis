"""
`seis.pick.filterpicker()` and `seis.pick.ar_aic()` with the errors of the
original programs, FilterPicker 1.1.0 and ObsPy 1.5.2, to compare with them:
[About the pickers](../about/pick.qmd#differences-from-the-originals).
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from seis.citations import cite
from seis.citations._bib import OBSPY
from seis.core._params import compiled_names
from seis.pick import core


@cite("lomax2012")
def filterpicker(
    waveforms,
    *,
    filter_window: float = 3.0,
    long_window: float = 5.0,
    up_window: float = 0.2,
    trigger_threshold: float = 10.0,
    pick_threshold: float = 10.0,
    period_ratio: int = 2,
    phases: Mapping[str, str | None] = {"Z": "P"},
) -> pd.DataFrame:
    """The picks of FilterPicker 1.1.0. Everything is as for
    `seis.pick.filterpicker()`."""
    return core._filterpicker(**locals(), legacy=True)


@cite("leonard1999", "akazawa2004", *OBSPY)
@compiled_names(freqmin="frequency_min", freqmax="frequency_max")
def ar_aic(
    waveforms,
    *,
    frequency_min: float = 1.0,
    frequency_max: float = 15.0,
    p_lta: float = 1.0,
    p_sta: float = 0.1,
    s_lta: float = 4.0,
    s_sta: float = 1.0,
    p_order: int = 2,
    s_order: int = 6,
    p_window: float = 0.1,
    s_window: float = 0.2,
) -> pd.DataFrame:
    """The picks of ObsPy's ``ar_pick``. Everything is as for
    `seis.pick.ar_aic()`."""
    return core._ar_aic(**locals(), legacy=True)


__all__ = ["ar_aic", "filterpicker"]
