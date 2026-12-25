"""
Every documented function that takes a catalog or stations takes a file of them
too, reads it once, and gives what it gives for the objects read from it.
"""

from __future__ import annotations

import inspect
from functools import cache
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot
from shared import documented_objects, resolve, written

import seis
import seis.io as sio
from seis import core, examples, greens, locate, source
from seis import waveform as wf
from seis.associate import real
from seis.io import _api
from seis.locate import hypoinverse

DATA = examples.make_source(n_events=6, n_stations=8)
MODEL, WAVES = DATA.model, DATA.waveforms
PICKS = DATA.catalog.picks.drop(columns="event_id")
IDS = DATA.catalog.events["event_id"]
START = DATA.catalog.origins["time"].min()
DAY = START.strftime("%Y-%m-%d")
TWO = pd.DataFrame({"id": [1, 2]})
REGION = [(39, -121), (39, -119), (41, -119), (41, -121)]
ETAS = {
    "background_rate": 20, "k": 0.2, "alpha": 1.5, "c": 600, "p": 1.1, "tau": 1e8,
    "d": 1e6, "gamma": 1.2, "q": 1.7, "b_value": 1.0, "reference_magnitude": 1.0,
}  # fmt: skip


def write_catalog(path) -> None:
    """The events of ``DATA``, located, with a magnitude, a mechanism and location
    errors, and 100 more without picks."""
    located = hypoinverse.locate(DATA.catalog, DATA.inventory, MODEL)
    rng = np.random.default_rng(0)
    ids = [*IDS, *(f"smi:local/more/{i}" for i in range(100))]
    north, east = rng.uniform(-300, 300, (2, 100))
    more = {
        "event_id": ids[len(IDS) :],
        "time": pd.date_range(START, periods=100, freq="min"),
        "latitude": 40 + north / 111e3,
        "longitude": -120 + east / 85e3,
        "depth": 8000 + east,
    }
    origins = pd.concat([located.origins, pd.DataFrame(more)], ignore_index=True)
    of = pd.DataFrame({"event_id": ids})
    size = np.round(1 + rng.exponential(0.4, len(ids)), 1)
    strike, rake = rng.uniform((0, 60), (360, 120), (len(ids), 2)).T
    tables = {
        "events": pd.concat([located.events, of[len(IDS) :]], ignore_index=True),
        "picks": located.picks,
        "arrivals": located.arrivals,
        "origins": origins.assign(horizontal_uncertainty=5, depth_uncertainty=10),
        "magnitudes": of.assign(magnitude=size, magnitude_type="Mw"),
        "focal_mechanisms": of.assign(strike_1=strike, dip_1=60, rake_1=rake),
    }
    sio.write_events(tables, path)


@cache
def times() -> pd.DataFrame:
    return locate.catalog_differential_times(DATA.catalog).assign(cc=1.0)


@cache
def spectra():
    return source.spectra(DATA.catalog, WAVES)


@cache
def fits() -> pd.DataFrame:
    return source.fit_spectra(DATA.catalog, DATA.inventory, MODEL, spectra())


def detections() -> pd.DataFrame:
    """A new event, 90 s after the first."""
    picks = DATA.catalog.picks
    like = picks[(picks["event_id"] == IDS[0]) & (picks["phase_hint"] == "P")]
    numbers = ["sampling_rate", "statistic", "cc", "magnitude", "magnitude_uncertainty"]
    return like[["network", "station", "event_id"]].assign(
        magnitude_type="Mw",
        time=like["time"] + pd.Timedelta("90s"),
        event_time=like["time"],
        magnitude_uncertainty_shared=0.0,
        **dict.fromkeys(numbers, 1.0),
    )


@cache
def store() -> greens.Store:
    medium = {"velocity_p": 6000, "velocity_s": 3464, "density": 2700}
    return greens.wholespace.compute(
        **medium, source_depths=[5e3, 3e4], distances=[0, 1e5], sampling_rate=5
    )


def real_picks(f, stations) -> pd.DataFrame:
    with TemporaryDirectory() as directory:
        real.io.write_picks(PICKS, f"{directory}/picks", date=DAY)
        return f(f"{directory}/picks", stations, date=DAY)


def points(ax) -> list:
    """The points and lines of a picture."""
    pyplot.close(ax.figure)
    offsets = [np.asarray(drawn.get_offsets()) for drawn in ax.collections]
    return offsets + [line.get_xydata() for line in ax.lines]


#: How each function is called (``f``) with a catalog ``c`` and stations ``s``.
CALLS = {
    "associate.octo.associate": lambda f, c, s: f(PICKS, s, MODEL),
    "associate.octo.station_tables": lambda f, c, s: (
        f(MODEL, s, depth_min=0, depth_max=2e4).depths
    ),
    "associate.real.associate": lambda f, c, s: f(PICKS, s, MODEL, search_radius=3e4),
    "associate.real.io.read_picks": lambda f, c, s: real_picks(f, s),
    "associate.real.io.write_stations": lambda f, c, s: written(f, s),
    "catalog.b_positive": lambda f, c, s: f(c),
    "catalog.b_value": lambda f, c, s: f(c, 1.0),
    "catalog.compare_planes": lambda f, c, s: f(
        pd.DataFrame({"event_id": IDS, "strike": 40.0, "dip": 50.0}), c
    ),
    "catalog.completeness_magnitude": lambda f, c, s: f(c),
    "catalog.decluster": lambda f, c, s: f(c, method="windows"),
    "catalog.event_planes": lambda f, c, s: f(c, max_separation=300, n_trials=10),
    "catalog.fault_planes": lambda f, c, s: f(c, n_trials=10),
    "catalog.fit_etas": lambda f, c, s: f(c, 1.0, REGION),
    "catalog.simulate_etas": lambda f, c, s: f(
        ETAS, REGION, START, START + pd.Timedelta("1D"), catalog=c
    ),
    "core.channel_table": lambda f, c, s: f(s),
    "core.concat_tables": lambda f, c, s: f([c]),
    "core.select.join_stations": lambda f, c, s: f(PICKS, s),
    "core.select.located_picks": lambda f, c, s: f(DATA.catalog, s).channels,
    "core.select.missing_stations": lambda f, c, s: f(PICKS.assign(station="X"), s),
    "core.to_catalog": lambda f, c, s: core.to_tables(f(c)),
    "core.to_pydantic": lambda f, c, s: core.to_tables(f(c)),
    "core.to_tables": lambda f, c, s: f(c),
    "detect.associate": lambda f, c, s: f(detections(), c),
    "detect.make_detectors": lambda f, c, s: f(c, WAVES, pre=0.5, post=1.5).table,
    "greens.basis_seismograms": lambda f, c, s: f(store(), (40, -120, 8e3), s),
    "greens.seismograms": lambda f, c, s: f(store(), c, s),
    "io.number_events": lambda f, c, s: f(c),
    "io.write_events": lambda f, c, s: sio.read_events(
        text=written(f, c, file_format="quakeml")
    ),
    "io.write_stations": lambda f, c, s: written(f, s, file_format="stationxml"),
    "locate.catalog_differential_times": lambda f, c, s: f(c),
    "locate.growclust.relocate": lambda f, c, s: f(
        c, s, MODEL, differential_times=times()
    ),
    "locate.hypodd.io.read_dt_cc": lambda f, c, s: f(
        text="# 1 2 0.0\nS000 0.1 1.0 P\n", events=TWO, stations=s
    ),
    "locate.hypodd.io.read_dt_ct": lambda f, c, s: f(
        text="# 1 2\nS000 1.1 1.0 1.0 P\n", events=TWO, stations=s
    ),
    "locate.hypodd.io.read_phase": lambda f, c, s: f(
        text="# 2024 1 1 0 0 0 40 -120 8 1 0 0 0 1\nS000 1.0 1.0 P\n", stations=s
    ),
    "locate.hypodd.io.write_events": lambda f, c, s: written(
        f, sio.number_events(c)[0]
    ),
    "locate.hypodd.io.write_stations": lambda f, c, s: written(f, s),
    "locate.hypodd.ph2dt_differential_times": lambda f, c, s: f(c, s, min_obs=4),
    "locate.hypodd.relocate": lambda f, c, s: f(
        c, s, MODEL, differential_times=times(), min_obs=4
    ),
    "locate.hypoinverse.io.write_archive": lambda f, c, s: written(f, c, s),
    "locate.hypoinverse.io.write_delays": lambda f, c, s: written(
        f, [("S000", "P", 0.1), ("S000", "S", 0.1)], s
    ),
    "locate.hypoinverse.io.write_stations": lambda f, c, s: written(f, s),
    "locate.hypoinverse.locate": lambda f, c, s: f(c, s, MODEL),
    "locate.hypoinverse.origin_table": lambda f, c, s: f(c),
    "locate.invert_velocity_model": lambda f, c, s: f(c, s, MODEL, n_trials=2),
    "locate.nonlinloc.io.write_obs": lambda f, c, s: written(f, c, s),
    "locate.nonlinloc.locate": lambda f, c, s: f(c, s, MODEL, grid_spacing=1e3),
    "locate.nonlinloc.location_samples": lambda f, c, s: f(
        c, s, MODEL, grid_spacing=1e3
    ),
    "locate.nonlinloc.travel_time_grids": lambda f, c, s: f(s, MODEL, grid_spacing=1e3),
    "pick.polarity": lambda f, c, s: f(WAVES, c),
    "source.fit_spectra": lambda f, c, s: f(c, s, MODEL, spectra()),
    "source.hash.focal_mechanisms": lambda f, c, s: f(
        c,
        s,
        MODEL,
        sp_ratios=PICKS[["network", "station"]].assign(event_id=IDS[0], sp_ratio=2),
    ),
    "source.isola.moment_tensors": lambda f, c, s: f(
        c,
        s,
        None,
        WAVES,
        store=store(),
        frequency_min=0.2,
        frequency_max=1.0,
        window_length=30.0,
        trial_depths=[8e3, 1e4],
        settings={"datum": 0.0, "n_bootstrap": 3, "n_samples": 100},
    ),
    "source.local_magnitudes": lambda f, c, s: f(c, s, source.wood_anderson(WAVES)),
    "source.satsi.stress_field": lambda f, c, s: f(
        c, horizontal_spacing=1e4, n_bootstrap=5
    ),
    "source.satsi.stress_tensor": lambda f, c, s: f(c, n_bootstrap=5),
    "source.spectra": lambda f, c, s: f(c, WAVES),
    "source.spectral_magnitudes": lambda f, c, s: f(c, fits()),
    "surface.dispersion_energy": lambda f, c, s: f(
        WAVES, [0.5, 1.0], [2e3, 3e3], catalog=c, stations=s
    ),
    "surface.measure_dispersion": lambda f, c, s: f(
        WAVES, [0.5, 1.0], catalog=c, stations=s, min_snr=0
    ),
    "taup.pierce_points": lambda f, c, s: f(c, s),
    "taup.ray_paths": lambda f, c, s: f(c, s),
    "taup.travel_time_grids": lambda f, c, s: f(s, distance_max=2e4, depth_max=1e4),
    "taup.travel_times": lambda f, c, s: f(c, s),
    "waveform.correlation_differential_times": lambda f, c, s: f(c, WAVES),
    "waveform.rotate": lambda f, c, s: f(WAVES, "->ZNE", stations=s),
    "viz.magnitude_frequency": lambda f, c, s: points(f(c)),
    "viz.map_events": lambda f, c, s: points(f(c, stations=s)),
    "viz.records": lambda f, c, s: points(f(WAVES, c)),
    "viz.section": lambda f, c, s: points(f(c, (40, -121), (40, -119))),
    "viz.stereonet": lambda f, c, s: f(c).lines[0].get_xydata(),
    "waveform.trim_to": lambda f, c, s: f(WAVES, c, pre=0.5, post=1.5),
}


#: What is new in every id and in every object that seis makes.
NEW = r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}|creation_time=[^)]*"


def tables_of(result) -> list:
    """What a result holds, without what is new in every run."""
    if isinstance(result, core.EventTables):
        result = [*result.as_dict().values()]
    if isinstance(result, dict):
        result = [*result.values()]
    if isinstance(result, pd.DataFrame):
        result = result.drop(columns="creation_time", errors="ignore")
        numbers = result.select_dtypes(["number", "bool", "datetime"])
        text = result.drop(columns=numbers.columns).astype(str)
        return [numbers, text.replace(NEW, "", regex=True)]
    if isinstance(result, seis.Spool):
        result = [patch.data for patch in result]
    if isinstance(result, tuple | list):
        return [x for one in result for x in tables_of(one)]
    return [pd.DataFrame({"value": np.ravel(result)})]


def takers() -> set[str]:
    """The documented functions with a ``catalog`` or ``stations``, but for PyOcto's
    interface, a reader of Hypoinverse's own files and what makes an inventory of a
    table."""
    found = set()
    for name, obj in documented_objects():
        function = getattr(obj, "__func__", obj)
        if not inspect.isfunction(function) or ".compat." in name:
            continue
        if {"catalog", "stations"} & set(inspect.signature(function).parameters):
            found.add(name)
    return found - {
        "inventory.Inventory.from_table",
        "locate.hypoinverse.io.read_inputs",
    }


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    base = tmp_path_factory.mktemp("files")
    write_catalog(base / "events.xml")
    sio.write_stations(DATA.inventory, base / "stations.xml")
    return base / "events.xml", str(base / "stations.xml")


@pytest.mark.filterwarnings("ignore::seis.warnings.SeisWarning")
@pytest.mark.parametrize("name", sorted(takers() | set(CALLS)))
def test_a_file_gives_what_its_objects_give(name, files, monkeypatch):
    """A function without a row in ``CALLS`` needs one."""
    call, function = CALLS[name.replace(".legacy", "")], resolve(name)
    want = call(function, sio.read_events(files[0]), seis.read_inventory(files[1]))
    read, reader = [], _api._read

    def noted(kind, source, *args, **kwargs):
        read.append(source)
        return reader(kind, source, *args, **kwargs)

    monkeypatch.setattr(_api, "_read", noted)
    want, got = tables_of(want), tables_of(call(function, *files))
    assert len(set(read)) == len(read) > 0
    assert sum(map(len, want))
    for a, b in zip(got, want, strict=True):
        pd.testing.assert_frame_equal(a, b, check_exact=True)


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_a_file_of_a_station_table_gives_what_the_table_gives(suffix, tmp_path):
    """Also what a channel table doesn't have: the angles and sampling rates."""
    table = DATA.inventory.channels
    path = tmp_path / f"stations.{suffix}"
    (table.to_csv if suffix == "csv" else table.to_parquet)(path, index=False)
    sio.write_stations(path, tmp_path / "stations.xml")
    again = seis.read_inventory(tmp_path / "stations.xml").channels
    names = ["azimuth", "dip", "sampling_rate"]
    assert table[names].notna().all(axis=None)
    pd.testing.assert_frame_equal(again[names], table[names])
    got, want = (wf.rotate(WAVES, "->ZNE", stations=s) for s in (path, table))
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a.data, b.data)
