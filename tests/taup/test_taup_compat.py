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
        assert a.ray_param_index == b.ray_param_index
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


def _list_ops(arrivals, arrival_type):
    """What ObsPy's list operations of Arrivals give: (type, length) or the
    exception's type."""

    def run(op):
        try:
            out = op()
        except Exception as e:
            return type(e).__name__
        return (type(out).__name__, len(out)) if hasattr(out, "__len__") else out

    one = arrivals[2]
    ops = {
        "slice": lambda: arrivals[:2],
        "copy": lambda: arrivals.copy(),
        "add arrival": lambda: arrivals[:2] + one,
        "add arrivals": lambda: arrivals[:2] + arrivals[2:],
        "add list": lambda: arrivals[:2] + list(arrivals[2:]),
        "add int": lambda: arrivals[:2] + 1,
        "times 2": lambda: arrivals * 2,
        "times float": lambda: arrivals * 2.0,
    }

    def iadd(x):
        a = arrivals.copy()
        a += x
        return a

    def imul(x):
        a = arrivals.copy()
        a *= x
        return a

    def setitem(i, x):
        a = arrivals.copy()
        a[i] = x
        return a

    def append(x):
        a = arrivals.copy()
        a.append(x)
        return a

    ops |= {
        "iadd arrival": lambda: iadd(one),
        "iadd list": lambda: iadd([one]),
        "imul 3": lambda: imul(3),
        "imul float": lambda: imul(1.5),
        "set arrival": lambda: setitem(0, one),
        "set slice": lambda: setitem(slice(0, 1), [one, one]),
        "set other": lambda: setitem(0, 1),
        "set slice other": lambda: setitem(slice(0, 1), [1]),
        "append arrival": lambda: append(one),
        "append other": lambda: append(1),
    }
    out = {k: run(op) for k, op in ops.items()}
    out["item"] = isinstance(arrivals[0], arrival_type)
    out["model kept"] = arrivals[:2].model is arrivals.model
    return out


def test_arrivals_list(model):
    """The list operations of Arrivals give what ObsPy's give."""
    args = (100.0, 50.0, ["P", "pP", "S"])
    ours = _list_ops(model.get_travel_times(*args), Arrival)
    theirs = _list_ops(
        obspy.taup.TauPyModel("iasp91").get_travel_times(*args),
        obspy.taup.helper_classes.Arrival,
    )
    assert ours == theirs
    assert ours["times 2"] == ("Arrivals", 6) and ours["add list"] == "TypeError"
    arrivals = model.get_travel_times(*args)
    assert repr(arrivals).startswith("[Arrival('P'")
    assert (
        repr(SeismicPhase("P")) == "SeismicPhase('P')" and str(SeismicPhase("P")) == "P"
    )
    # an empty phase list: no arrivals, as ObsPy
    empty = model.get_travel_times(10.0, 30.0, [])
    assert isinstance(empty, Arrivals) and len(empty) == 0
    theirs = obspy.taup.TauPyModel("iasp91").get_travel_times(10.0, 30.0, [])
    assert len(theirs) == 0
    for plot in (arrivals.plot_times, arrivals.plot_rays, arrivals.plot):
        with pytest.raises(NotImplementedError, match="not ported"):
            plot()


def test_arrival_checks_as_obspy(model):
    a = model.get_travel_times(10.0, 30.0, ["P"])[0]
    args = (a.phase, 30.0, a.time, a.purist_dist, a.ray_param)
    tail = ("P", "P", 10.0, 0.0, a.takeoff_angle, a.incident_angle)
    assert Arrival(*args, a.ray_param_index, *tail).ray_param_index == 175
    with pytest.raises(ValueError, match="NaN"):
        Arrival(a.phase, 30.0, float("nan"), 0.0, 0.0, 0, *tail)
    with pytest.raises(ValueError, match="negative"):
        Arrival(*args, -1, *tail)
    with pytest.raises(NotImplementedError, match="angles"):
        Arrival(*args, 0, "P", "P", 10.0, 0.0)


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
