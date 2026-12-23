"""
NonLinLoc with its errors, to compare results with the original's.

`locate()` is `seis.locate.nonlinloc.locate()` with the original's counts of
stations and their distances, its orientation of the confidence ellipsoid, its
estimate of Vp/Vs and its largest probability
([About NonLinLoc](../about/nonlinloc.qmd#differences-from-the-original)).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import pandas as pd

from seis._patch import Patch, Spool
from seis.core._params import takes_settings
from seis.core.proj import Projection
from seis.core.stations import StationsLike
from seis.locate.nonlinloc.core import SETTINGS, _locate_catalog


@takes_settings(SETTINGS)
def locate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame | Spool | str | os.PathLike | None = None,
    *,
    grids: Spool | Sequence[Patch] | None = None,
    projection: Projection | str | None = None,
    vp_vs_ratio: float | None = None,
    delays: Sequence[tuple[str, str, float]] | pd.DataFrame | None = None,
    grid_spacing: float = 500.0,
    search_spacing: float = 1000.0,
    margin: float = 30000.0,
    max_depth: float | None = None,
    pick_uncertainty: float = 0.05,
    model_uncertainty: Sequence[float] | bool = (0.02, 0.05, 2.0),
    min_picks: int = 4,
    settings: Mapping | None = None,
):
    """
    Locate the events of a catalog as NonLinLoc does, errors included.

    The parameters and the result are those of
    `seis.locate.nonlinloc.locate()`.
    """
    return _locate_catalog(True, **locals())


__all__ = ["locate"]
