"""
Example datasets with known truth, for trying out and testing the programs.

- `load()` returns one of the named datasets (`names()`) as an `Example`:
  every guide of the documentation starts from one.
- `make_synthetic()` and `make_source()` make new datasets with your own
  sizes, geometry, noise and seed (`SyntheticExample`, `SourceExample`),
  `make_swarm()` the continuous records of small earthquakes that are alike
  (`SwarmExample`), and `make_dvv_pair()` noise correlations of known
  velocity changes.
- `radiation()` gives the polarities and amplitudes of a mechanism
  (`seis.source.double_couple_tensor()`), as the datasets use them.

```python
import seis.locate.hypoinverse as hypo
from seis import examples

ex = examples.load()
located = hypo.locate(ex.catalog, ex.inventory, ex.model)
```
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from seis._patch import Spool
from seis.core._mechanism import tensor_from_planes
from seis.core._relative import catalog_differential_times
from seis.core.geo import gps2dist_azimuth
from seis.core.grid import station_label, travel_time_and_angles
from seis.core.proj import Projection
from seis.core.tables import EventTables
from seis.core.times import from_seconds
from seis.core.velocity import grids_of, layered_to_grid, velocity_grid
from seis.examples._swarm import SwarmExample, make_swarm
from seis.examples._synthetic import (
    DEFAULT_MODEL,
    SourceExample,
    SyntheticExample,
    make_dvv_pair,
    make_source,
    make_synthetic,
    radiation,
)
from seis.inventory import Inventory

__all__ = [
    "DEFAULT_MODEL",
    "Example",
    "SourceExample",
    "SwarmExample",
    "SyntheticExample",
    "load",
    "make_dvv_pair",
    "make_source",
    "make_swarm",
    "make_synthetic",
    "names",
    "radiation",
]


@dataclass
class Example:
    """
    An example dataset: everything the programs take.

    Parameters
    ----------
    catalog : seis.core.EventTables
        Events with P and S picks (P with polarities) and starting origins a
        few kilometres from the true locations. `seis.core.to_catalog()` gives
        an ObsPy catalog of them, `seis.core.to_pydantic()` a pydantic one.
    inventory : seis.Inventory
        The stations.
    model : pandas.DataFrame or seis.Spool
        Velocity model the picks were computed in: a 1D model, a table
        (`seis.core.velocity.layered_model()`), or for ``"synthetic3d"`` a 3D
        one, a spool of grids (`seis.core.velocity.velocity_grid()`).
    differential_times : pandas.DataFrame
        Catalog differential times between event pairs of ``catalog``
        (`seis.locate.catalog_differential_times()`), relative to
        its starting origins. After locating, make new ones from the
        located catalog: they depend on the origin times.
    truth : pandas.DataFrame
        The true origins, one row per event: ``event_id``, ``time``,
        ``latitude``, ``longitude`` and ``depth`` (m below sea level).
    """

    catalog: EventTables
    inventory: Inventory
    model: pd.DataFrame | Spool
    differential_times: pd.DataFrame
    truth: pd.DataFrame


def _synthetic() -> Example:
    data = make_synthetic(n_events=12, n_stations=16, seed=3)
    return Example(
        catalog=data.catalog,
        inventory=data.inventory,
        model=data.model,
        differential_times=catalog_differential_times(data.catalog),
        truth=data.truth,
    )


#: Frame and nodes of the ``synthetic3d`` model (m): x and y east and north
#: of 40°N 120°W, depth below sea level.
_FRAME = "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
_SPACING = 1000.0
_X = np.arange(-45000.0, 45500.0, _SPACING)
_DEPTH = np.arange(-1000.0, 25500.0, _SPACING)


def _synthetic3d() -> Example:
    import seis.locate.nonlinloc as nll

    data = make_synthetic(n_events=12, n_stations=16, seed=3)
    projection = Projection.from_trans(_FRAME)
    layers = grids_of(
        layered_to_grid(data.model, _X, _X, _DEPTH, projection, spacing=_SPACING)
    )
    # 10% faster toward the east, varying over about 30 km
    factor = 1.0 + 0.05 * np.tanh(_X[:, None, None] / 15000.0)
    model = velocity_grid(
        layers["vp"].data * factor,
        layers["vs"].data * factor,
        x=_X,
        y=_X,
        depth=_DEPTH,
        projection=projection,
    )

    # Named, so the dataset does not change with NonLinLoc's default.
    grids = nll.travel_time_grids(
        data.inventory, model, angles=True, settings={"solver": "plfd"}
    )
    stations = data.inventory.stations.set_index("station")
    truth = data.truth
    ex, ey = projection.to_xy(truth["latitude"].values, truth["longitude"].values)
    ez = truth["depth"].values
    tensor = tensor_from_planes(30.0, 60.0, 90.0, 1.0)
    picks = data.catalog.picks
    of = list(zip(picks["station"], picks["phase_hint"], strict=True))
    for code, phase in dict.fromkeys(of):
        rows = picks.index[[key == (code, phase) for key in of]]
        grid = grids.select(station=station_label("XX", code), phase=phase)
        arrival = travel_time_and_angles(grid, ex, ey, ez)
        # (one pick of each event, in the order of the events)
        picks.loc[rows, "time"] = from_seconds(arrival["time"], truth["time"])
        if phase == "P":
            place = stations.loc[code, ["latitude", "longitude"]]
            _, azimuth, _ = gps2dist_azimuth(
                truth["latitude"], truth["longitude"], *place
            )
            up = [
                radiation(tensor, *angles)[0] > 0
                for angles in zip(azimuth, arrival["takeoff_angle"], strict=True)
            ]
            picks.loc[rows, "polarity"] = np.where(up, "positive", "negative")
    catalog = data.catalog.replace(picks=picks)
    return Example(
        catalog=catalog,
        inventory=data.inventory,
        model=model,
        differential_times=catalog_differential_times(catalog),
        truth=truth,
    )


_DATASETS = {"synthetic": _synthetic, "synthetic3d": _synthetic3d}


def names() -> tuple[str, ...]:
    """The names of the example datasets."""
    return tuple(_DATASETS)


def load(name: str = "synthetic") -> Example:
    """
    Load an example dataset.

    Each call makes the dataset anew.

    Parameters
    ----------
    name : str, default "synthetic"
        The dataset (see `names()`).

        ``"synthetic"``: 12 events near 40°N 120°W recorded at 16 stations,
        with exact first-arrival picks in a four-layer model and a known
        double-couple mechanism (strike 30°, dip 60°, rake 90°).

        ``"synthetic3d"``: the same events and stations with picks from a
        laterally varying 3D model (the four-layer model, 5% slower in the
        west and 5% faster in the east), which is the example's ``model``:
        grids of ``vp`` and ``vs`` (m/s) on 1000 m cells, x and y from
        -45000 to 45000 m in an azimuthal equidistant frame centred on 40°N
        120°W, depth -1000 to 25000 m. Picks are first-arrival times from NonLinLoc's
        travel-time grids of that model interpolated at the true hypocentres,
        and P polarities use the grids' take-off angles.

    Returns
    -------
    Example
        The dataset.

    Raises
    ------
    ValueError
        If ``name`` is not an example dataset.
    """
    try:
        make = _DATASETS[name]
    except KeyError:
        raise ValueError(
            f"unknown example {name!r}; choose one of {list(_DATASETS)}"
        ) from None
    return make()
