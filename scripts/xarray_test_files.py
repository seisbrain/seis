"""
Write the files of the tests that xarray wrote: ``tests/io/data`` and
``tests/greens/data``.

    python scripts/xarray_test_files.py [folder of the repository]

The grids and models are written with xarray alone, in the layout seis has
used since its first NetCDF files. The Green's-function store is what
``write_greens`` writes, through xarray until the commit that added this
script: with the seis of a later commit the script writes seis's own.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

PROJECTION = "SIMPLE 35.0 -117.0 0.0"


def grid_variables() -> dict:
    """The coordinates of a small grid as xarray takes them."""
    down = {"units": "m", "positive": "down"}
    return {
        "x": ("x", np.arange(2) * 1000.0, {"units": "m"}),
        "y": ("y", np.arange(3) * 1000.0, {"units": "m"}),
        "depth": ("depth", -1000.0 + np.arange(4) * 500.0, down),
    }


def files() -> dict[str, xr.Dataset]:
    """The files by name: a 3D model, travel times with packed take-off
    angles (some of whose words are NaNs with payloads), a layered model, and
    coordinates of every kind."""
    dims = ("x", "y", "depth")
    spacing = {"spacing": (1000.0, 1000.0, 500.0), "projection": PROJECTION}
    vp = np.linspace(5000.0, 7000.0, 24).reshape(2, 3, 4)
    velocity = {"grid_type": "VELOCITY_METERS", "units": "m/s", **spacing}
    model = xr.Dataset(
        {"vp": (dims, vp, velocity), "vs": (dims, vp / 1.75, velocity)},
        coords=grid_variables(),
        attrs={"projection": PROJECTION},
    )
    words = np.arange(24, dtype=np.uint32) + 0x7FC00001
    words[1::2] = 0x3F800000 + np.arange(12)
    station = {"station": "XX_B_", "source": (1000.0, 2000.0, 3000.0), "phase": "P"}
    times = xr.Dataset(
        {
            "time": (
                dims,
                np.sqrt(np.arange(24, dtype=np.float32)).reshape(2, 3, 4),
                {"grid_type": "TIME", "units": "s", **spacing, **station},
            ),
            "angles": (
                dims,
                words.view(np.float32).reshape(2, 3, 4),
                {"grid_type": "ANGLE", **spacing, **station},
            ),
        },
        coords=grid_variables(),
        attrs={"projection": PROJECTION, "station": "XX_B_"},
    )
    layered = xr.Dataset(
        {"vp": ("depth", [5800.0, 6300.0, 8100.0]), "vs": ("depth", [3e3, 36e2, 47e2])},
        coords={"depth": [0.0, 5500.0, 32000.0]},
        attrs={"name": "crust"},
    )
    mixed = xr.DataArray(
        np.arange(12, dtype=np.int32).reshape(2, 3, 2),
        dims=("distance", "component", "node"),
        coords={
            "distance": [0.0, 250.0],
            "component": ["ZSS", "R", "é"],
            "t0": (("distance", "component"), np.arange(6.0).reshape(2, 3)),
            "depth": 8000.0,
            "station": "XX.A.",
        },
        attrs={"count": 3, "lead": 0.5},
    )
    # (the name xarray gives an array without one)
    mixed = mixed.to_dataset(name="__xarray_dataarray_variable__")
    return {"model": model, "times": times, "layered": layered, "mixed": mixed}


def pack(folder: Path, dest: Path) -> None:
    """A zarr store as one zip file."""
    shutil.make_archive(str(dest.with_suffix("")), "zip", folder)


def main(root: Path) -> None:
    from seis import io as sio
    from seis import synthetic

    data = root / "tests/io/data"
    data.mkdir(exist_ok=True)
    (root / "tests/greens/data").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, ds in files().items():
            encoding = {v: {"_FillValue": None} for v in ds.variables}
            ds.to_netcdf(data / f"{name}_3.nc", engine="scipy", encoding=encoding)
            ds.to_netcdf(data / f"{name}_4.nc", engine="h5netcdf", encoding=encoding)
            store = Path(tmp) / f"{name}.zarr"
            ds.to_zarr(store, consolidated=False, encoding=encoding)
            pack(store, data / f"{name}_zarr.zip")
        # The store of `greens_helpers.small_store()` with these arguments.
        store = synthetic.wholespace.compute(
            velocity_p=6000.0,
            velocity_s=3464.0,
            density=2700.0,
            source_depths=[3000.0, 4000.0],
            distances=[0.0, 1000.0, 2000.0],
            sampling_rate=[(0.0, 50.0), (1500.0, 25.0)],
            components=["ZEX", "REX"],
            duration=1.0,
        )
        sio.write_greens(store, Path(tmp) / "store.zarr")
        pack(Path(tmp) / "store.zarr", root / "tests/greens/data/store_zarr.zip")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
