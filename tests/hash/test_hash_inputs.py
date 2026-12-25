"""What `focal_mechanisms()` gives the engine: the arrays it runs on."""

from __future__ import annotations

import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from hash_helpers import add_arrivals, engine_calls, sp_ratios, true_origins
from obspy.core.event import Event, Origin, Pick, WaveformStreamID
from shared import make_synthetic

import seis.io as sio
from seis import LayeredModel
from seis.core import to_catalog
from seis.core.geo import gps2dist_azimuth
from seis.core.tables import to_tables
from seis.source import double_couple_tensor
from seis.source.hash import focal_mechanisms, legacy
from seis.warnings import EventSkippedWarning

MECHANISM = (30.0, 60.0, 90.0)


@pytest.fixture(scope="module")
def dataset():
    ds = make_synthetic(n_events=4, n_stations=32, mechanism=MECHANISM)
    return add_arrivals(true_origins(ds))


def _quiet(f, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kw)


def _inputs(*args, function=focal_mechanisms, **kw):
    """The arguments that a run of ``function`` gives the engine, by name."""
    with engine_calls() as calls:
        _quiet(function, *args, **({"n_trials": 1} | kw))
    ((inputs, _),) = calls
    return inputs


@pytest.mark.parametrize("rays", ["tables", "given"])
def test_the_result_is_the_engines(dataset, rays):
    """The planes and the statistics of the catalog are the engine's."""
    models = (dataset.inventory, dataset.model) if rays == "tables" else ()
    ratios = sp_ratios(dataset, double_couple_tensor(*MECHANISM, 1.0))
    with engine_calls() as calls:
        tables = focal_mechanisms(
            to_tables(dataset.catalog), *models, sp_ratios=ratios, n_trials=5, seed=3
        ).catalog.focal_mechanisms
    ((inputs, out),) = calls
    ids = [str(e.resource_id) for e in dataset.catalog]
    assert inputs["use_sp_ratios"] is True
    assert (inputs["polarity"] == 0).any()
    assert np.isfinite(inputs["log_sp_ratio"]).all()
    expected = {"tables", "depth", "depth_sigma"}
    if rays == "given":
        expected = {"takeoff", "azimuth_sigma", "takeoff_sigma"}
    assert expected <= set(inputs)
    # one solution per event here
    sol = out["solution_event"]
    assert list(sol) == list(range(len(ids)))
    assert list(tables["event_id"]) == ids
    for column, name in (
        ("strike_1", "strike"),
        ("rake_1", "rake"),
        ("azimuthal_gap", "azimuthal_gap"),
        ("station_polarity_count", "n_polarities"),
        ("misfit", "misfit_fraction"),
        ("station_distribution_ratio", "station_distribution_ratio"),
        ("quality", "solution_quality"),
        ("probability", "probability"),
        ("n_acceptable", "n_acceptable"),
    ):
        np.testing.assert_array_equal(tables[column], out[name])


def test_inputs_follow_the_selection(dataset):
    """Skipped events are left out (with the warning), and polarities only
    without sp_ratios."""
    cat = to_catalog(dataset.catalog)
    cat[1].preferred_origin().depth = 500_000.0
    models = (dataset.inventory, dataset.model)
    with pytest.warns(EventSkippedWarning, match="below the takeoff tables"):
        focal_mechanisms(cat, *models, n_trials=1)
    inputs = _inputs(cat, *models)
    assert len(inputs["depth"]) == 3 == len(inputs["offsets"]) - 1
    assert inputs["use_sp_ratios"] is False
    assert set(np.unique(inputs["polarity"])) <= {-1, 1}
    # the takeoff tables reach max_station_distance
    far = _inputs(cat, *models, max_station_distance=400e3)
    assert far["tables"][0].distances[-1] >= 400e3


def test_models_may_be_files(dataset, tmp_path):
    path = tmp_path / "model.csv"
    sio.write_velocity_model(dataset.model, path)
    from_file = _inputs(dataset.catalog, dataset.inventory, path)
    given = _inputs(dataset.catalog, dataset.inventory, dataset.model)
    np.testing.assert_array_equal(
        from_file["tables"][0].angles, given["tables"][0].angles
    )


def _drivers_flat_earth(qlat, qlon, flat, flon):
    """
    Distance (m) and azimuth (degrees) of each station as HASH's sample
    drivers compute them (hash_driver2.f lines 160 and 189-193; the same
    in hash_driver3.f and hash_driver4.f), in single precision as there.
    """
    f = np.float32
    degrad = f(180.0) / f(3.1415927)
    aspect = np.cos(f(qlat) / degrad)
    dx = (np.asarray(flon, f) - f(qlon)) * f(111.2) * aspect
    dy = (np.asarray(flat, f) - f(qlat)) * f(111.2)
    distance = np.sqrt(dx**2 + dy**2)
    azimuth = f(90.0) - np.arctan2(dy, dx) * degrad
    azimuth = np.where(azimuth < 0, azimuth + f(360.0), azimuth)
    return distance.astype(np.float64) * 1000.0, azimuth.astype(np.float64)


def test_station_distances_and_azimuths_are_geodesic():
    """
    With takeoff tables, the distance and azimuth of each station are the
    WGS84 geodesic's (Karney's, `seis.core.geo.gps2dist_azimuth`), not
    those of the flat earth of HASH's sample drivers, also in `legacy`
    (PORTING.md deviation 22).
    """
    lat0, lon0 = 34.213, -118.537  # the 1994 Northridge epicentre
    n = 40
    bearing = np.radians(4.5 + 9.0 * np.arange(n))  # eight per distance
    nominal = np.tile([10e3, 50e3, 100e3, 150e3, 200e3], n // 5)
    stations = pd.DataFrame(
        {
            "network": "XX",
            "station": [f"S{i:02d}" for i in range(n)],
            "latitude": lat0 + nominal * np.cos(bearing) / 111_195.0,
            "longitude": lon0
            + nominal * np.sin(bearing) / (111_195.0 * np.cos(np.radians(lat0))),
            "elevation": 0.0,
        }
    )
    t0 = obspy.UTCDateTime(1994, 1, 17, 12, 30, 55)
    picks = [
        Pick(
            time=t0 + 1.0 + i,
            waveform_id=WaveformStreamID("XX", code, "", "HHZ"),
            phase_hint="P",
            polarity="positive",
            onset="impulsive",
        )
        for i, code in enumerate(stations["station"])
    ]
    origin = Origin(time=t0, latitude=lat0, longitude=lon0, depth=18000.0)
    event = Event(origins=[origin], picks=picks)
    event.preferred_origin_id = origin.resource_id
    model = LayeredModel(
        depth_min=[0.0, 10000.0], vp=[5500.0, 6300.0], vs=[3200.0, 3600.0]
    )
    # The rows shuffled, so each pick must find its own station's coordinates.
    shuffled = stations.iloc[np.random.default_rng(0).permutation(n)]
    catalog = obspy.Catalog([event])
    inputs = _inputs(catalog, shuffled, model)
    options = dict(function=legacy.focal_mechanisms, max_station_distance=250e3)
    engine = _inputs(catalog, shuffled, model, **options)
    assert engine["legacy_hash_v12"] is True

    # The observations are in pick order, which is station order here.
    lat, lon = stations["latitude"], stations["longitude"]
    distance, azimuth, _ = gps2dist_azimuth(lat0, lon0, lat, lon)
    for got in (inputs, engine):
        np.testing.assert_allclose(got["distance"], distance, rtol=0, atol=1e-3)
        np.testing.assert_allclose(got["azimuth"], azimuth, rtol=0, atol=1e-9)

    # The drivers' flat earth is off by a known amount at 200 km.
    flat_distance, flat_azimuth = _drivers_flat_earth(lat0, lon0, lat, lon)
    far = nominal == 200e3
    relative = np.abs(flat_distance - distance)[far] / distance[far]
    turn = np.abs((flat_azimuth - azimuth + 180.0) % 360.0 - 180.0)[far]
    assert 1e-3 < relative.max() < 5e-3
    assert 0.1 < turn.max() < 1.0
