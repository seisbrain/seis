"""focal_mechanism_inputs: the arrays focal_mechanisms runs on, as numbers."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hash_helpers import add_arrivals, sp_ratios, true_origins

import seis.io as sio
from seis.core import to_obspy
from seis.core.tables import to_tables
from seis.examples import double_couple_tensor, make_synthetic
from seis.source.hash import (
    EventSkippedWarning,
    focal_mechanism_inputs,
    focal_mechanisms,
    focal_mechanisms_arrays,
)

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
    ratios = sp_ratios(dataset, double_couple_tensor(*MECHANISM))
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
    with pytest.raises(ValueError, match="max_distance"):
        focal_mechanism_inputs(cat, max_distance=float("nan"))
    # the takeoff table reaches max_distance
    far = _quiet(
        focal_mechanism_inputs,
        cat,
        dataset.inventory,
        dataset.model,
        max_distance=400.0,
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
