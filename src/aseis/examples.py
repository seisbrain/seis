"""
Example datasets for trying out the programs.

Every program page of the documentation starts from one of these:

```python
import aseis.hypoinverse as hypo
from aseis import examples

ex = examples.load()
located = hypo.locate(ex.catalog, ex.inventory, ex.model)
```
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr
from obspy import Catalog, Inventory
from obspy.geodetics import gps2dist_azimuth

from aseis.core.grid import make_grid, station_label, travel_time_and_angles
from aseis.core.proj import Projection
from aseis.core.relative import catalog_differential_times
from aseis.core.velocity import layered_to_grid
from aseis.testing import (
    double_couple_tensor,
    make_synthetic_dataset,
    radiation,
)

__all__ = ["Example", "load", "names"]


@dataclass
class Example:
    """
    An example dataset: everything the programs take.

    Parameters
    ----------
    catalog : obspy.Catalog
        ObsPy catalog with P and S picks (P with polarities) and starting
        origins a few kilometres from the true locations.
    inventory : obspy.Inventory
        ObsPy inventory with the station coordinates.
    model : xarray.Dataset
        Velocity model the picks were computed in, a Dataset: 1D
        (`aseis.core.velocity.layered_model()`), or for
        ``"synthetic3d"`` 3D (`aseis.core.velocity.velocity_grid()`).
    differential_times : pandas.DataFrame
        Catalog differential times between event pairs of ``catalog``
        (`aseis.core.relative.catalog_differential_times()`), relative to
        its starting origins. After locating, make new ones from the
        located catalog: they depend on the origin times.
    truth : pandas.DataFrame
        The true origins, one row per event: ``event_id``, ``time``,
        ``latitude``, ``longitude`` and ``depth`` (m below sea level).
    """

    catalog: Catalog
    inventory: Inventory
    model: xr.Dataset
    differential_times: pd.DataFrame
    truth: pd.DataFrame


def _synthetic() -> Example:
    data = make_synthetic_dataset(n_events=12, n_stations=16, seed=3)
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
    import aseis._aseis.nonlinloc as _nll

    data = make_synthetic_dataset(n_events=12, n_stations=16, seed=3)
    projection = Projection.from_trans(_FRAME)
    model = layered_to_grid(data.model, _X, _X, _DEPTH, projection, spacing=_SPACING)
    # 10% faster toward the east, varying over about 30 km
    x = model["x"].values[:, None, None]
    for v in ("vp", "vs"):
        model[v].values *= 1.0 + 0.05 * np.tanh(x / 15000.0)

    stations = [s for net in data.inventory for s in net]
    labels = [station_label("XX", s.code) for s in stations]
    sx, sy = projection.to_xy(
        np.array([s.latitude for s in stations]),
        np.array([s.longitude for s in stations]),
    )
    sxyz = np.column_stack([sx, sy, np.zeros(len(stations))])
    origin, spacing = [_X[0], _X[0], _DEPTH[0]], [_SPACING] * 3
    grids = _nll.grid2time(
        # SLOW_LEN: spacing / velocity (s)
        [spacing[0] / model[v].values for v in ("vp", "vs")],
        origin,
        spacing,
        labels,
        sxyz,
        phase=["P", "S"],
        mode="3D",
        angles=True,
        # Named, so the dataset does not change with NonLinLoc's default.
        solver="plfd",
    )
    truth = data.truth
    ex, ey = projection.to_xy(truth["latitude"].values, truth["longitude"].values)
    ez = truth["depth"].values
    tensor = double_couple_tensor(30.0, 60.0, 90.0)
    times = {}
    for k, g in enumerate(grids):
        phase, i = ("P", "S")[k // len(labels)], k % len(labels)
        attrs = dict(station=labels[i], source=tuple(sxyz[i]), phase=phase)
        grid = xr.Dataset(
            {
                name: make_grid(
                    g[key],
                    origin=origin,
                    spacing=spacing,
                    grid_type=kind,
                    projection=projection,
                    **attrs,
                )
                for name, key, kind in (
                    ("time", "times", "TIME"),
                    ("angles", "angles", "ANGLE"),
                )
            }
        )
        times[stations[i].code, phase] = travel_time_and_angles(grid, ex, ey, ez)
    for e, event in enumerate(data.catalog):
        t0, row = truth["time"].iloc[e], truth.iloc[e]
        for pick in event.picks:
            sta, phase = pick.waveform_id.station_code, pick.phase_hint
            tt = times[sta, phase]
            pick.time = t0 + float(tt["time"][e])
            if phase == "P":
                s = next(s for s in stations if s.code == sta)
                _, az, _ = gps2dist_azimuth(
                    row["latitude"], row["longitude"], s.latitude, s.longitude
                )
                p_amp, _ = radiation(tensor, az, float(tt["takeoff_angle"][e]))
                pick.polarity = "positive" if p_amp > 0 else "negative"
    return Example(
        catalog=data.catalog,
        inventory=data.inventory,
        model=model,
        differential_times=catalog_differential_times(data.catalog),
        truth=truth,
    )


_DATASETS = {"synthetic": _synthetic, "synthetic3d": _synthetic3d}


def names() -> tuple[str, ...]:
    """The names of the example datasets."""
    return tuple(_DATASETS)


def load(name: str = "synthetic") -> Example:
    """
    Load an example dataset.

    Each call returns new objects, so they can be changed freely.

    Parameters
    ----------
    name : str, default "synthetic"
        The dataset (see `names()`).

        ``"synthetic"``: 12 events near 40°N 120°W recorded at 16 stations,
        with exact first-arrival picks in a four-layer model and a known
        double-couple mechanism (strike 30°, dip 60°, rake 90°).

        ``"synthetic3d"``: the same events and stations with picks from a
        laterally varying 3D model (the four-layer model, 5% slower in the
        west and 5% faster in the east), which is the example's ``model``: a
        Dataset with ``vp`` and ``vs`` (m/s) on 1000 m cells, x and y from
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
