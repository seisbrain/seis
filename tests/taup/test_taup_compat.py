"""seis.taup.compat: ObsPy's TauPyModel interface."""

from __future__ import annotations

import obspy.taup
import pytest

from seis import taup
from seis.taup.compat import Arrival, Arrivals, SeismicPhase, TauPyModel


@pytest.fixture(scope="module")
def model():
    return TauPyModel("iasp91")


def test_obspy_code_runs_unchanged(model):
    ours = model.get_travel_times(
        source_depth_in_km=10.0, distance_in_degree=35.0, phase_list=["P", "S"]
    )
    theirs = obspy.taup.TauPyModel("iasp91").get_travel_times(
        source_depth_in_km=10.0, distance_in_degree=35.0, phase_list=["P", "S"]
    )
    assert [a.name for a in ours] == [a.name for a in theirs]
    for a, b in zip(ours, theirs, strict=True):
        for attr in (
            "distance",
            "source_depth",
            "receiver_depth",
            "time",
            "ray_param",
            "ray_param_sec_degree",
            "takeoff_angle",
            "incident_angle",
            "purist_dist",
            "purist_distance",
        ):
            assert getattr(a, attr) == pytest.approx(getattr(b, attr), rel=1e-9), attr
        assert a.phase.name == b.phase.name and str(a) == str(b)
        assert a.purist_name == b.purist_name
        assert a.pierce is None and a.path is None
    assert str(ours) == str(theirs)


def test_geo(model):
    ours = model.get_travel_times_geo(10.0, 0.0, 0.0, 30.0, 40.0, ["P"])
    theirs = obspy.taup.TauPyModel("iasp91").get_travel_times_geo(
        10.0, 0.0, 0.0, 30.0, 40.0, ["P"]
    )
    assert ours[0].time == pytest.approx(theirs[0].time, abs=1e-9)
    assert ours[0].distance == pytest.approx(theirs[0].distance, abs=1e-12)


def test_arrivals_list(model):
    arrivals = model.get_travel_times(100.0, 50.0, ["P", "pP", "S"])
    head = arrivals[:2]
    assert isinstance(head, Arrivals) and head.model is arrivals.model
    assert isinstance(arrivals[0], Arrival)
    assert isinstance(arrivals.copy(), Arrivals) and len(arrivals.copy()) == 3
    both = head + arrivals[2]
    assert isinstance(both, Arrivals) and len(both) == 3
    assert len(head + list(arrivals[2:])) == 3
    with pytest.raises(TypeError):
        _ = head + 1
    assert repr(arrivals).startswith("[Arrival('P'")
    assert (
        repr(SeismicPhase("P")) == "SeismicPhase('P')" and str(SeismicPhase("P")) == "P"
    )


def test_skipped_phases_warn(model):
    with pytest.warns(taup.PhaseSkippedWarning, match="Pb"):
        assert len(model.get_travel_times(10.0, 10.0, ["Pb", "P"])) == 1


def test_not_ported_and_refused(model, tmp_path):
    for method in (
        model.get_pierce_points,
        model.get_ray_paths,
        model.get_pierce_points_geo,
        model.get_ray_paths_geo,
    ):
        with pytest.raises(NotImplementedError, match="not ported"):
            method(10.0, 30.0)
    with pytest.raises(NotImplementedError, match="planet_flattening"):
        TauPyModel(planet_flattening=1 / 298.257)
    with pytest.raises(ValueError, match="npz"):
        TauPyModel(str(tmp_path / "x.npz"))
    with pytest.raises(NotImplementedError, match="ray_param_tol"):
        model.get_travel_times(10.0, 30.0, ray_param_tol=1e-3)
    with pytest.raises(ValueError, match="distance_in_degree"):
        model.get_travel_times(10.0)
    with pytest.raises(ValueError, match="phase"):
        model.get_travel_times(10.0, 30.0, ["Pxx"])
