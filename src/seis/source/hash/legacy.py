"""
The mechanisms of HASH v1.2, its errors included, to compare with it:
`focal_mechanisms()` is called as `seis.source.hash.focal_mechanisms()`. What
differs is in [About HASH](../about/hash.qmd#differences-from-the-original).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

from seis.core._params import takes_settings
from seis.core.earth import ModelLike
from seis.core.stations import StationsLike
from seis.source.hash.core import SETTINGS, FocalMechanisms, run


@takes_settings(SETTINGS)
def focal_mechanisms(
    catalog,
    stations: StationsLike | None = None,
    velocity_model: ModelLike | Sequence[ModelLike] | None = None,
    *,
    sp_ratios: pd.DataFrame | None = None,
    min_picks: int = 8,
    max_azimuthal_gap: float = 90.0,
    max_takeoff_gap: float = 60.0,
    max_station_distance: float = 120_000.0,
    bad_fraction: float = 0.1,
    depth_uncertainty: float | None = None,
    n_trials: int = 30,
    seed: int = 0,
    settings: Mapping | None = None,
) -> FocalMechanisms:
    """
    `seis.source.hash.focal_mechanisms()` with the errors of HASH v1.2.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Located events; all parameters are those of
        `seis.source.hash.focal_mechanisms()`.
    stations : path, Inventory or pandas.DataFrame, optional
        The stations.
    velocity_model : LayeredModel, GradientModel, table, path or a list, optional
        The model to trace the rays in, up to its top, or several.
    sp_ratios : pandas.DataFrame, optional
        The S/P amplitude ratios.
    min_picks : int, default 8
        Fewest polarities, and S/P ratios, of an event.
    max_azimuthal_gap, max_takeoff_gap : float, default 90.0 and 60.0
        Largest gaps (degrees).
    max_station_distance : float, default 120000.0
        Farthest station (m) that counts.
    bad_fraction : float, default 0.1
        The share of the polarities that may be wrong.
    depth_uncertainty : float, optional
        Standard deviation (m) of the depths.
    n_trials : int, default 30
        Number of trials.
    seed : int, default 0
        Seed of the random numbers.
    settings : dict, optional
        HASH's other parameters.

    Returns
    -------
    catalog : Catalog or EventTables
        The catalog with the mechanisms, of the kind given.
    """
    return run(
        catalog,
        stations,
        velocity_model,
        sp_ratios=sp_ratios,
        depth_uncertainty=depth_uncertainty,
        settings=settings,
        legacy=True,
        min_picks=min_picks,
        max_azimuthal_gap=max_azimuthal_gap,
        max_takeoff_gap=max_takeoff_gap,
        max_station_distance=max_station_distance,
        bad_fraction=bad_fraction,
        n_trials=n_trials,
        seed=seed,
    )


__all__ = ["focal_mechanisms"]
