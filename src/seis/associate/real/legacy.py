"""
The association of REAL, its errors included, to compare with it:
`associate()` is called as `seis.associate.real.associate()`. What differs is in
[About REAL](../about/real.qmd#differences-from-the-original).
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from seis.associate._picks import Association
from seis.associate.real.core import SETTINGS, run
from seis.citations import cite
from seis.core._params import compiled_names, takes_settings
from seis.core.earth import ModelLike
from seis.core.stations import StationsLike


@cite("zhang2019real", "zhang2022locflow", "ingber1989", "crotwell1999")
@compiled_names(max_depth="depth_max")
@takes_settings(SETTINGS)
def associate(
    picks: pd.DataFrame,
    stations: StationsLike,
    velocity_model: ModelLike | None = None,
    *,
    velocity_p: float | None = None,
    velocity_s: float | None = None,
    search_radius: float,
    horizontal_spacing: float | None = None,
    depth_max: float = 40_000.0,
    depth_spacing: float = 2_000.0,
    max_station_distance: float | None = None,
    min_picks: int = 8,
    min_p_picks: int = 3,
    min_s_picks: int = 0,
    max_rms: float = 0.5,
    settings: Mapping | None = None,
) -> Association:
    """
    `seis.associate.real.associate()` with the errors of REAL.

    Parameters
    ----------
    picks : pandas.DataFrame
        A pick table; all parameters are those of `seis.associate.real.associate()`.
    stations : path, Inventory or pandas.DataFrame
        The stations.
    velocity_model : LayeredModel, pandas.DataFrame, str or PathLike, optional
        The velocity model.
    velocity_p, velocity_s : float, optional
        Its velocities (m/s), in place of it.
    search_radius : float
        How far (m) around the first station the event is searched.
    horizontal_spacing : float, optional
        Horizontal spacing (m) of the sources tried; a fifth of
        ``search_radius`` if not given.
    depth_max, depth_spacing : float, default 40000.0 and 2000.0
        Deepest source tried (m below sea level) and their vertical spacing (m).
    max_station_distance : float, optional
        Farthest station (m) whose picks count.
    min_picks, min_p_picks, min_s_picks : int, default 8, 3 and 0
        The fewest picks of an event.
    max_rms : float, default 0.5
        Largest scatter (s) of the origin times.
    settings : dict, optional
        REAL's other parameters.

    Returns
    -------
    catalog : seis.core.EventTables
        The events, as `seis.associate.real.associate()` gives them.
    """
    return Association(
        run(
            picks,
            stations,
            velocity_model,
            velocity_p,
            velocity_s,
            settings=settings,
            search_radius=search_radius,
            horizontal_spacing=horizontal_spacing,
            depth_max=depth_max,
            depth_spacing=depth_spacing,
            max_station_distance=max_station_distance,
            min_picks=min_picks,
            min_p_picks=min_p_picks,
            min_s_picks=min_s_picks,
            max_rms=max_rms,
            legacy_real=True,
        )
    )


__all__ = ["associate"]
