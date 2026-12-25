"""
NonLinLoc with its errors, to compare results with the original's.

`locate()` is `seis.locate.nonlinloc.locate()` with the original's counts of
stations and their distances, its orientation of the confidence ellipsoid and its
estimate of Vp/Vs
([About NonLinLoc](../about/nonlinloc.qmd#differences-from-the-original)).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import pandas as pd

from seis._patch import Patch, Spool
from seis.core._params import takes_settings
from seis.core.stations import StationsLike
from seis.locate._failed import Location
from seis.locate.nonlinloc.core import _LOCATE_SETTINGS, _locate_catalog


@takes_settings(_LOCATE_SETTINGS)
def locate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | Spool | str | os.PathLike | None = None,
    *,
    grids: Spool | Sequence[Patch] | None = None,
    vp_vs_ratio: float | None = None,
    delays: Sequence[tuple[str, str, float]] | pd.DataFrame | None = None,
    grid_spacing: float | None = None,
    margin: float = 30000.0,
    depth_max: float | None = None,
    pick_uncertainty: float = 0.05,
    model_uncertainty: Sequence[float] = (0.02, 0.05, 2.0),
    min_picks: int = 4,
    settings: Mapping | None = None,
) -> Location:
    """
    Locate the events of a catalog as NonLinLoc does, errors included.

    The parameters and the result are those of
    `seis.locate.nonlinloc.locate()`, but ``grid_spacing`` is 500 m without one.
    """
    return _locate_catalog(True, **locals())


__all__ = ["locate"]
