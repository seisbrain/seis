"""
ISOLA with its errors, to compare results with the original's.

`moment_tensors()` is `seis.source.isola.moment_tensors()` with one Gram matrix
for every time shift and two errors of the uncertainties
([About ISOLA](../about/isola.qmd#differences-from-isola)).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from seis.core._params import compiled_names, takes_settings
from seis.core.earth import ModelLike
from seis.core.stations import StationsLike
from seis.source.isola.core import SETTINGS, MomentTensors, _moment_tensors


@compiled_names(freqmin="frequency_min", freqmax="frequency_max")
@takes_settings(SETTINGS)
def moment_tensors(
    catalog,
    stations: StationsLike,
    velocity_model: ModelLike | None,
    waveforms,
    *,
    frequency_min: float,
    frequency_max: float,
    window_length: float,
    store=None,
    trial_depths: float | Sequence[float] | None = None,
    search_radius: float = 0.0,
    time_shift_min: float = -10.0,
    time_shift_max: float = 10.0,
    mode: str = "deviatoric",
    covariance: str = "none",
    seed: int = 0,
    station_settings: pd.DataFrame | None = None,
    settings: Mapping | None = None,
) -> MomentTensors:
    """
    Compute centroid moment tensors as ISOLA does, errors included.

    Parameters
    ----------
    catalog, stations, velocity_model, waveforms, store, station_settings : as there
        The inputs of `seis.source.isola.moment_tensors()`.
    frequency_min, frequency_max, window_length : float
        The band (Hz) and the length (s) of the records, as there.
    trial_depths, search_radius, time_shift_min, time_shift_max : optional
        The search, as there.
    mode, covariance, seed, settings : optional
        The inversion, as there.

    Returns
    -------
    catalog : Catalog or EventTables
        The catalog with the new mechanisms, as there.
    trials : pandas.DataFrame
        The fit of each trial source, as there, but with a ``covariance`` too the
        ``correlation`` is of the records as they are, and can be above 1.
    """
    return _moment_tensors(True, **locals())


__all__ = ["moment_tensors"]
