"""
Hypoinverse 1.41 with its errors, to compare results with the original's.

`locate()` is `seis.locate.hypoinverse.locate()` with travel times cut to
0.01 s, azimuths in whole degrees, rounded station coordinates and five errors
of the travel times
([About Hypoinverse](../about/hypoinverse.qmd#differences-from-the-original)).
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import pandas as pd

from seis.core._params import compiled_names, takes_settings
from seis.core.earth import ModelLike
from seis.core.stations import StationsLike
from seis.locate._failed import Location
from seis.locate.hypoinverse.core import SETTINGS, CrustModel, _locate


@compiled_names(pick_uncertainty="reading_error")
@takes_settings(SETTINGS)
def locate(
    catalog,
    stations: StationsLike,
    velocity_model: ModelLike | CrustModel,
    *,
    vp_vs_ratio: float | None = None,
    s_velocity_model: CrustModel | str | os.PathLike | None = None,
    delays: Sequence[tuple[str, str, float]] | pd.DataFrame | None = None,
    start_from: str = "catalog",
    trial_depth: float | None = None,
    fix_depth: bool = False,
    min_picks: int = 4,
    reading_error: float = 0.1,
    full_weight_distance: float = 50000.0,
    settings: Mapping | None = None,
) -> Location:
    """
    Locate the events of a catalog as Hypoinverse 1.41 does, errors included.

    The parameters and the result are those of
    `seis.locate.hypoinverse.locate()`, but for one thing: the depths of
    every layered model are below its top, which is at the mean elevation of
    the stations closest to the epicentre found, wherever the model starts.
    Three parameters take Hypoinverse's own kinds of models besides:

    Parameters
    ----------
    velocity_model : LayeredModel, pandas.DataFrame, str, PathLike or CrustModel
        A `seis.LayeredModel()`, a table of layers, or the path of a file; or a
        `~~seis.locate.hypoinverse.CrustModel` of the P velocities. In one with a
        gradient, ``trial_depths`` are below sea level and ``ielmin`` has no effect.
    s_velocity_model : CrustModel, str or PathLike, optional
        The S velocities of a ``CrustModel``, a second one, or of a CRH file, a
        second file; or give ``vp_vs_ratio``.
    settings : dict, optional
        One more: ``posb``, default 0, a constant (s) added to the S times that
        ``vp_vs_ratio`` gives, for a ``CrustModel``.
    """
    return _locate(True, **locals())


__all__ = ["locate"]
