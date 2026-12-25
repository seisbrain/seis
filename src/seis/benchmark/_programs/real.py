"""REAL: `associate` against the original REAL (C, OpenMP) on the same
picks and settings.

The picks are those of `seis.examples.make_synthetic` (one event an hour,
16 stations, 0.01 s of noise) in a half-space, the model REAL takes
without a travel-time table. Both search the
same grid with the same settings; the original reads REAL's files, written
untimed."""

from __future__ import annotations

import inspect
import os
import tempfile
from pathlib import Path

import pandas as pd

import seis.associate.real as real
import seis.test.reference.real.core as reference
from seis.associate.real import io as rio
from seis.benchmark._harness import Case, timed
from seis.benchmark._programs import _data
from seis.core.earth import LayeredModel
from seis.core.stations import channel_table, first_channels
from seis.examples import make_synthetic

TITLE = "REAL"
SHORT = "REAL"
ORIGINAL = "REAL (C, OpenMP)"
ORIGINAL_THREADED = True
CASES = {
    "associate": Case("events", (25, 100, 400), quick=(25,), realistic=100),
}

VP, VS = 6000.0, 3500.0
M_PER_DEGREE = 111_190.0
#: The grid (degrees and km, as REAL's -R) and the cutoff (degrees), within
#: the stations' extent (0.789), to which REAL lowers a larger one.
RADIUS, DEPTH, SPACING, DEPTH_SPACING, CUTOFF = 0.1, 20.0, 0.02, 2.0, 0.78
#: REAL has no way to leave ``nxd`` out.
NXD = 0.5


def missing() -> str | None:
    return _data.missing_programs("REAL")


def _dataset(size):
    model = LayeredModel(depth_min=[0.0], vp=VP, vs=VS)
    return make_synthetic(n_events=size, velocity_model=model, pick_noise=0.01, seed=3)


def setup(case, size):
    ds = _data.cached(f"real-{size}", lambda: _dataset(size))
    picks = ds.catalog.picks.drop(columns="event_id")
    return ds.inventory, picks


def _settings(date: pd.Timestamp, latitude: float) -> tuple[str, str, str, str]:
    """REAL's -D, -R, -V and -S of the same search as `run_seis`, for
    picks timed from the midnight of ``date`` and stations about ``latitude``."""
    options = inspect.signature(real.associate).parameters
    s = [options[k].default for k in ("min_p_picks", "min_s_picks", "min_picks")]
    s += [0, options["max_rms"].default]
    s += [real.SETTINGS[k] for k in ("dtps", "nrt", "drt")]
    s += [NXD, real.SETTINGS["rsel"]]
    return (
        f"{date.year}/{date.month}/{date.day}/{latitude}",
        f"{RADIUS}/{DEPTH}/{SPACING}/{DEPTH_SPACING}/0/360/{CUTOFF}",
        f"{VP / 1000}/{VS / 1000}",
        "/".join(str(v) for v in s),
    )


def prepare(case, inputs, impl):
    """REAL's station list and pick files, written untimed, the day of
    their times and the mean latitude, about which seis's grid is square."""
    if impl == "seis":
        return inputs
    inventory, picks = inputs
    folder = Path(
        tempfile.mkdtemp(prefix="real-", dir=os.environ.get("SEIS_BENCH_CACHE"))
    )
    date = pd.Timestamp(picks["time"].min()).floor("D")
    stations = first_channels(channel_table(inventory))
    rio.write_stations(stations, folder / "station.dat")
    rio.write_picks(picks, folder / "picks", date=date.to_datetime64())
    return folder, date, float(stations["latitude"].mean())


def run_seis(case, inputs, threads):
    inventory, picks = inputs
    real.associate(
        picks,
        inventory,
        LayeredModel(depth_min=0, vp=VP, vs=VS),
        search_radius=RADIUS * M_PER_DEGREE,
        horizontal_spacing=SPACING * M_PER_DEGREE,
        depth_max=DEPTH * 1000.0,
        depth_spacing=DEPTH_SPACING * 1000.0,
        max_station_distance=CUTOFF * M_PER_DEGREE,
        settings={"nxd": NXD},
    )


def run_original(case, inputs, threads):
    folder, date, latitude = inputs
    D, R, V, S = _settings(date, latitude)
    with timed((reference, "run_program")) as native:
        reference.run(
            folder / "station.dat",
            folder / "picks",
            D=D,
            R=R,
            V=V,
            S=S,
            directory=folder,
            threads=threads,
        )
    return {"native": native[0]}
