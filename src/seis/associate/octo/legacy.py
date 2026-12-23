"""
The association of PyOcto 0.2.2, its errors included, to compare with it:
`associate()` is called as `seis.associate.octo.associate()`. What differs is in
[About Octo](../about/octo.qmd#differences-from-the-original).
"""

from __future__ import annotations

import os
from collections.abc import Mapping

import pandas as pd

from seis.associate.octo.core import SETTINGS, run
from seis.associate.octo.models import StationTables
from seis.citations import cite
from seis.citations._bib import EIKONAL
from seis.core import tables as T
from seis.core._params import takes_settings
from seis.core.stations import StationsLike


@cite("lomax2000", *EIKONAL)
@takes_settings(SETTINGS)
def associate(
    picks: pd.DataFrame,
    stations: StationsLike,
    velocity_model: pd.DataFrame | str | os.PathLike | tuple | StationTables,
    *,
    search_radius: float = 20_000.0,
    min_depth: float = 0.0,
    max_depth: float = 50_000.0,
    min_picks: int = 10,
    min_p_picks: int = 3,
    min_s_picks: int = 0,
    max_time_spread: float = 1.5,
    settings: Mapping | None = None,
) -> T.EventTables:
    """
    `seis.associate.octo.associate()` with the errors of PyOcto 0.2.2.

    Parameters
    ----------
    picks : pandas.DataFrame
        A pick table; all parameters are those of `seis.associate.octo.associate()`.
    stations : Inventory or pandas.DataFrame
        The stations.
    velocity_model : pandas.DataFrame, str, PathLike or tuple of float
        The velocity model.
    search_radius, min_depth, max_depth : float, default 20000.0, 0.0 and 50000.0
        Where events are searched (m).
    min_picks, min_p_picks, min_s_picks : int, default 10, 3 and 0
        The fewest picks of an event.
    max_time_spread : float, default 1.5
        How far (s) a pick may be from its predicted time.
    settings : dict, optional
        PyOcto's other parameters.

    Returns
    -------
    seis.core.EventTables
        The events, as `seis.associate.octo.associate()` gives them.
    """
    return run(
        picks,
        stations,
        velocity_model,
        search_radius=search_radius,
        depth_range=(min_depth, max_depth),
        settings=settings,
        min_picks=min_picks,
        min_p_picks=min_p_picks,
        min_s_picks=min_s_picks,
        max_time_spread=max_time_spread,
        legacy_pyocto=True,
    )


__all__ = ["associate"]
