"""focal_mechanism_inputs: the arrays focal_mechanisms runs on, as numbers."""

from __future__ import annotations

import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from hash_helpers import add_arrivals, sp_ratios, true_origins
from obspy.core.event import Event, Origin, Pick, WaveformStreamID

import seis.io as sio
from seis.core import to_obspy
from seis.core.geo import gps2dist_azimuth
from seis.core.tables import to_tables
from seis.core.velocity import layered_model
from seis.examples import make_synthetic
from seis.source import double_couple_tensor
from seis.source.hash import core as hash_core
from seis.source.hash import (
    focal_mechanism_inputs,
    focal_mechanisms,
    focal_mechanisms_arrays,
)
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


@pytest.mark.parametrize("rays", ["tables", "given"])
def test_inputs_give_the_catalog_result(dataset, rays):
    """focal_mechanisms is focal_mechanisms_arrays on these inputs: the
    planes and the QuakeML statistics of the catalog are the arrays'."""
    models = (dataset.inventory, dataset.model) if rays == "tables" else ()
    ratios = sp_ratios(dataset, double_couple_tensor(*MECHANISM, 1.0))
    kw = dict(n_trials=5, seed=3)
    inputs = focal_mechanism_inputs(dataset.catalog, *models, sp_ratios=ratios)
    out = focal_mechanisms_arrays(**inputs, **kw)
    tables = focal_mechanisms(
        to_tables(dataset.catalog), *models, sp_ratios=ratios, **kw
    ).focal_mechanisms
    ids = [str(e.resource_id) for e in dataset.catalog]
    assert list(out["event_id"]) == ids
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
    np.testing.assert_array_equal(tables["strike_1"], out["strike"])
    np.testing.assert_array_equal(tables["rake_1"], out["rake"])
    np.testing.assert_array_equal(tables["azimuthal_gap"], out["azimuthal_gap"])
    np.testing.assert_array_equal(tables["station_polarity_count"], out["n_polarities"])
    np.testing.assert_array_equal(tables["misfit"], out["misfit_fraction"])
    np.testing.assert_array_equal(
        tables["station_distribution_ratio"], out["station_distribution_ratio"]
    )


def test_inputs_follow_the_selection(dataset):
    """Skipped events are left out (with the warning), polarities only
    without sp_ratios, and the keywords are checked."""
    cat = to_obspy(dataset.catalog)
    cat[1].preferred_origin().depth = 500_000.0
    with pytest.warns(EventSkippedWarning, match="below the takeoff tables"):
        inputs = focal_mechanism_inputs(cat, dataset.inventory, dataset.model)
    assert len(inputs["event_id"]) == 3 == len(inputs["offsets"]) - 1
    assert str(cat[1].resource_id) not in set(inputs["event_id"])
    assert inputs["use_sp_ratios"] is False
    assert set(np.unique(inputs["polarity"])) <= {-1, 1}
    with pytest.raises(ValueError, match="stations are needed"):
        focal_mechanism_inputs(cat, velocity_models=dataset.model)
    with pytest.raises(ValueError, match="max_station_distance"):
        focal_mechanism_inputs(cat, max_station_distance=float("nan"))
    # the takeoff table reaches max_station_distance
    far = _quiet(
        focal_mechanism_inputs,
        cat,
        dataset.inventory,
        dataset.model,
        max_station_distance=400.0,
    )
    assert far["tables"][0].distances[-1] >= 400.0


def test_event_id_labels_are_checked(dataset):
    inputs = _quiet(focal_mechanism_inputs, dataset.catalog)
    labels = np.arange(len(inputs["event_id"]))
    out = focal_mechanisms_arrays(**(inputs | {"event_id": labels}), n_trials=1)
    assert list(out["event_id"]) == list(labels)
    for bad in (labels[:-1], labels.reshape(-1, 1)):
        with pytest.raises(ValueError, match="event_id: one label per event"):
            focal_mechanisms_arrays(**(inputs | {"event_id": bad}), n_trials=1)
    plain = {k: v for k, v in inputs.items() if k != "event_id"}
    assert "event_id" not in focal_mechanisms_arrays(**plain, n_trials=1)


def test_models_may_be_files(dataset, tmp_path):
    """velocity_models takes what focal_mechanisms takes: files too."""
    path = tmp_path / "model.csv"
    sio.write_velocity_model(dataset.model, path)
    from_file = focal_mechanism_inputs(dataset.catalog, dataset.inventory, path)
    given = focal_mechanism_inputs(dataset.catalog, dataset.inventory, dataset.model)
    np.testing.assert_array_equal(
        from_file["tables"][0].angles, given["tables"][0].angles
    )
    with pytest.raises(ValueError, match="at least one velocity model"):
        focal_mechanism_inputs(dataset.catalog, dataset.inventory, [])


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


def test_station_distances_and_azimuths_are_geodesic(monkeypatch):
    """
    With takeoff tables, the distance and azimuth of each station are the
    WGS84 geodesic's (Karney's, `seis.core.geo.gps2dist_azimuth`), not
    those of the flat earth of HASH's sample drivers, also with
    `legacy_hash_v12` (PORTING.md deviation 22).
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
    model = layered_model([0.0, 10000.0], [5500.0, 6300.0], [3200.0, 3600.0])
    # The rows shuffled, so each pick must find its own station's coordinates.
    shuffled = stations.iloc[np.random.default_rng(0).permutation(n)]
    catalog = obspy.Catalog([event])
    inputs = focal_mechanism_inputs(catalog, shuffled, model)
    # What focal_mechanisms gives the engine with legacy_hash_v12.
    engine = {}

    def spy(**kw):
        engine.update(kw)
        return focal_mechanisms_arrays(**kw)

    monkeypatch.setattr(hash_core, "focal_mechanisms_arrays", spy)
    legacy = dict(legacy_hash_v12=True, n_trials=1, max_station_distance=250e3)
    _quiet(focal_mechanisms, catalog, shuffled, model, **legacy)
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
