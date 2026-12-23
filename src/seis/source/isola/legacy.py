"""
ISOLA with its errors, to compare results with the original's.

`moment_tensors()` is `seis.source.isola.moment_tensors()` with one Gram matrix
for every time shift and two errors of the uncertainties
([About ISOLA](../about/isola.qmd#differences-from-isola)).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import pandas as pd

from seis.core.stations import StationsLike
from seis.source.isola.core import _moment_tensors


def moment_tensors(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike | None,
    waveforms,
    *,
    freqmin: float,
    freqmax: float,
    window_length: float,
    store=None,
    trial_depths: float | Sequence[float] | None = None,
    horizontal_spacing: float = 1000.0,
    search_radius: float = 0.0,
    time_shift: tuple[float, float] = (-10.0, 10.0),
    mode: str = "deviatoric",
    mechanism: Sequence[float] | None = None,
    covariance: str = "none",
    noise_length: float | None = None,
    n_bootstrap: int = 100,
    seed: int = 0,
    station_settings: pd.DataFrame | None = None,
    settings: Mapping | None = None,
):
    """
    Compute centroid moment tensors as ISOLA does, errors included.

    Parameters
    ----------
    catalog, stations, velocity_model, waveforms, store, station_settings : as there
        The inputs of `seis.source.isola.moment_tensors()`.
    freqmin, freqmax, window_length : float
        The band (Hz) and the length (s) of the records, as there.
    trial_depths, horizontal_spacing, search_radius, time_shift : optional
        The search, as there.
    mode, mechanism, covariance, noise_length, n_bootstrap, seed, settings : optional
        The inversion, as there.

    Returns
    -------
    Catalog or EventTables
        The catalog with the new mechanisms, as there.
    """
    return _moment_tensors(True, **locals())


__all__ = ["moment_tensors"]
