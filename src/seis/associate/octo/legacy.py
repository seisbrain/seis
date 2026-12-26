"""
The association of PyOcto 0.2.2, its errors included, to compare with it:
`associate()` is called as `seis.associate.octo.associate()`. What differs is in
[About Octo](../about/octo.qmd#differences-from-the-original).
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from seis.associate._picks import Association
from seis.associate.octo.core import SETTINGS, run
from seis.citations import cite
from seis.citations._bib import EIKONAL
from seis.core._params import takes_settings
from seis.core.earth import ModelLike
from seis.core.stations import StationsLike


@cite("lomax2000", *EIKONAL)
@takes_settings(SETTINGS)
def associate(
    picks: pd.DataFrame,
    stations: StationsLike,
    velocity_model: ModelLike | None = None,
    *,
    velocity_p: float | None = None,
    velocity_s: float | None = None,
    margin: float = 20_000.0,
    depth_min: float = 0.0,
    depth_max: float = 40_000.0,
    min_picks: int = 8,
    min_p_picks: int = 3,
    min_s_picks: int = 0,
    min_p_and_s_picks: int = 0,
    max_residual: float = 1.5,
    settings: Mapping | None = None,
) -> Association:
    """
    `seis.associate.octo.associate()` with the errors of PyOcto 0.2.2.

    Parameters
    ----------
    picks : pandas.DataFrame
        A pick table; all parameters are those of `seis.associate.octo.associate()`.
    stations : path, Inventory or pandas.DataFrame
        The stations.
    velocity_model : LayeredModel, pandas.DataFrame, str or PathLike, optional
        The velocity model.
    velocity_p, velocity_s : float, optional
        Its velocities (m/s), in place of it.
    margin, depth_min, depth_max : float, default 20000.0, 0.0 and 40000.0
        Where events are searched (m).
    min_picks, min_p_picks, min_s_picks : int, default 8, 3 and 0
        The fewest picks of an event.
    min_p_and_s_picks : int, default 0
        The fewest stations with both a P and an S pick.
    max_residual : float, default 1.5
        How far (s) a pick may be from its predicted time.
    settings : dict, optional
        PyOcto's other parameters.

    Returns
    -------
    catalog : seis.core.EventTables
        The events, as `seis.associate.octo.associate()` gives them.
    """
    return Association(
        run(
            picks,
            stations,
            velocity_model,
            velocity_p,
            velocity_s,
            margin=margin,
            depth_range=(depth_min, depth_max),
            settings=settings,
            min_picks=min_picks,
            min_p_picks=min_p_picks,
            min_s_picks=min_s_picks,
            min_p_and_s_picks=min_p_and_s_picks,
            max_residual=max_residual,
            legacy_pyocto=True,
        )
    )


__all__ = ["associate"]
