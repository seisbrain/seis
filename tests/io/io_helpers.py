"""Sample data of every kind for the aseis.io tests."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aseis.core.grid import make_grid
from aseis.core.proj import Projection
from aseis.core.velocity import layered_model, velocity_grid

#: Whether the optional ``aseis[io]`` extra is installed.
HAS_HDF5 = all(importlib.util.find_spec(m) for m in ("h5netcdf", "h5py"))
HAS_ZARR = importlib.util.find_spec("zarr") is not None

needs_zarr = pytest.mark.skipif(not HAS_ZARR, reason="needs aseis[io] (zarr)")
needs_hdf5 = pytest.mark.skipif(not HAS_HDF5, reason="needs aseis[io] (h5netcdf)")


def stations() -> pd.DataFrame:
    """A channel table with the codes pandas' own CSV reader would change."""
    return pd.DataFrame(
        {
            "network": ["NA", "XX", "XX"],
            "station": ["A1", "B", "NaN"],
            "location": ["00", "", "01"],
            "channel": ["HHZ", "", "EHZ"],
            "latitude": [1.5, -2.25, 0.1 + 0.2],
            "longitude": [3.0, 179.999999, -60.0],
            "elevation": [10.0, 2000.5, -5.0],
            "depth": [0.0, 0.0, 12.5],
        }
    )


def differential_times() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id_1": ["1", "smi:x/e1", "007"],
            "event_id_2": ["2", "smi:x/e2", "8"],
            "network": ["NA", "", "XX"],
            "station": ["A1", "B", "C"],
            "phase": ["P", "S", "P"],
            "dt": [0.125, -1.0 / 3.0, 0.0],
            "weight": [1.0, 0.5, 0.25],
            "cc": [0.9, np.nan, np.nan],
            "kind": ["cc", "ct", "cc"],
        }
    )


def model_1d() -> xr.Dataset:
    return layered_model(
        [0.0, 5500.0, 32000.0], [5800.0, 6300.0, 8100.0], [3360.0, 3600.0, 4700.0]
    )


def projection() -> Projection:
    return Projection.from_trans("SIMPLE 35.0 -117.0 0.0")


def model_3d() -> xr.Dataset:
    vp = np.linspace(5000.0, 7000.0, 2 * 3 * 4).reshape(2, 3, 4)
    return velocity_grid(
        vp,
        vp / 1.75,
        x=[0.0, 2000.0],
        y=[-1000.0, 1000.0, 3000.0],
        depth=[0.0, 1000.0, 2000.0, 3000.0],
        projection=projection(),
    )


def time_grid() -> xr.DataArray:
    """A TIME grid whose values include NaN payloads (bits must survive)."""
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    data.view(np.uint32).flat[:2] = [0x7FC00001, 0xFFC12345]
    return make_grid(
        data,
        origin=(0.0, 0.0, -1000.0),
        spacing=(1000.0, 1000.0, 500.0),
        grid_type="TIME",
        projection=projection(),
        station="XX_B_",
        source=(1000.0, 2000.0, 3000.0),
        phase="P",
    )


def same_bits(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
