"""The interface of `seis.simulate.specfem2d`: models, meshes, checks, output."""

from __future__ import annotations

import logging
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from seis._seis import specfem2d as binding

import seis.simulate.specfem2d as sf2
from seis.core import velocity

MODEL = velocity.layered_model(
    [0.0, 200.0], [1800.0, 3000.0], [900.0, 1700.0], density=[2000.0, 2300.0]
)
SHOT = {"moment_tensor": [1e9, 1e9, 1e9, 0.0, 0.0, 0.0]}
RECEIVERS = pd.DataFrame({"x": [700.0, 900.0], "depth": 0.0})


def small(**more) -> sf2.Mesh:
    section = sf2.section(MODEL, x=(0.0, 1200.0), bottom=600.0)
    return sf2.mesh(section, **{"max_frequency": 10.0, **more})


def test_a_mesh_follows_the_layers():
    m = small()
    assert m.material.shape == (4 + 4, 20)
    assert m.x.shape == m.depth.shape == (9, 21)
    np.testing.assert_allclose(
        m.depth[:, 0], [0, 50, 100, 150, 200, 300, 400, 500, 600]
    )
    assert m.material[3, 0] == 0
    assert m.material[4, 0] == 1
    size = m.check()
    assert size["elements"] == 160
    assert size["resolved_frequency"] == pytest.approx(900.0 / 60.0)
    assert not m.x.flags.writeable


def test_the_default_mesh():
    fine = small(elements_per_wavelength=sf2.DEFAULTS["elements_per_wavelength"])
    np.testing.assert_array_equal(small().x, fine.x)
    sh, psv = (small().check(waves=w)["memory"] for w in ("SH", "P-SV"))
    assert sh < psv == small().check()["memory"]
    with pytest.raises(ValueError, match="waves: must be"):
        small().check(waves="S")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"x": np.zeros(5)}, "must have two dimensions"),
        ({"material": np.full((8, 20), 0.9)}, "material: must be whole numbers"),
        ({"material": np.full((8, 20), np.nan)}, "material: must be whole numbers"),
    ],
)
def test_bad_arrays(change, message):
    m = small()
    names = ("x", "depth", "material", "materials", "max_frequency")
    with pytest.raises(ValueError, match=message):
        sf2.Mesh(**({n: getattr(m, n) for n in names} | change))


def test_a_coarse_mesh_is_an_error():
    m = small()
    with pytest.raises(ValueError, match=r"must be at most 15 Hz, got 16"):
        sf2.Mesh(m.x, m.depth, m.material, m.materials, max_frequency=16.0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"max_frequency": 0.0}, "max_frequency: must be"),
        ({"max_frequency": 1e6}, "at most 4000000 elements"),
        ({"elements_per_wavelength": 0.9}, "must be at least 1"),
    ],
)
def test_bad_meshes(change, message):
    with pytest.raises(ValueError, match=message):
        small(**change)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"x": (5.0, 5.0)}, "x: must be two increasing numbers"),
        ({"x": 5.0}, "x: must be two increasing numbers"),
        ({"bottom": 200.0}, "bottom: must be below"),
        ({"velocity_model": MODEL.drop(columns="density")}, "it has no density"),
        ({"velocity_model": MODEL.assign(vs=[-1.0, 900.0])}, "must be positive"),
    ],
)
def test_bad_sections(change, message):
    given = {"velocity_model": MODEL, "x": (0.0, 1200.0), "bottom": 600.0}
    with pytest.raises(ValueError, match=message):
        sf2.section(**(given | change))


def test_a_patch_of_receivers():
    receivers = RECEIVERS.assign(station=["A", "B"], network="XX")
    patch = sf2.simulate(
        small(), sf2.source(600.0, 100.0, **SHOT), receivers, duration=0.5,
        time="2020-01-01", sampling_rate=50.0,
    )  # fmt: skip
    assert patch.dims == ("seed_id", "time")
    assert patch.get_array("seed_id").tolist() == [
        "XX.A..XXZ", "XX.A..XXX", "XX.B..XXZ", "XX.B..XXX",
    ]  # fmt: skip
    np.testing.assert_allclose(patch.get_array("x"), [700, 700, 900, 900])
    time = patch.get_array("time")
    # the pulse of 4 Hz begins 0.375 s before its peak: 19 samples
    assert time[0] == np.datetime64("2019-12-31T23:59:59.620", "ns")
    assert time[-1] == np.datetime64("2020-01-01T00:00:00.500", "ns")
    assert patch.attrs["data_units"] == "m/s"
    assert patch.attrs["data_type"] == "velocity"
    assert np.abs(patch.data).max() > 0


def test_a_patch_along_a_cable():
    fibre = sf2.cable(
        [100.0, 700.0, 1100.0], [5.0, 5.0, 305.0], spacing=50.0, gauge_length=20.0
    )
    assert fibre.distance[0] == 10.0
    assert len(fibre.distance) == 22
    source = sf2.source(600.0, 100.0, **SHOT)
    patch = sf2.simulate(small(), source, fibre, duration=0.3)
    assert patch.dims == ("distance", "time")
    assert patch.shape[0] == 22
    assert patch.attrs["data_units"] == "1/s"
    x, depth = patch.get_array("x"), patch.get_array("depth")
    np.testing.assert_allclose([x[0], depth[0]], [110.0, 5.0])
    np.testing.assert_allclose([x[-1], depth[-1]], [1068.0, 281.0])


def test_a_gauge_round_a_bend_adds_its_pieces():
    """A motion of ``u = (x, z)`` stretches every direction by 1."""
    fibre = sf2.cable(
        [0.0, 30.0, 60.0], [0.0, 40.0, 0.0], spacing=10.0, gauge_length=30.0
    )
    terms, ends = fibre._terms()
    strain = terms[:, 0] * terms[:, 2] + terms[:, 1] * terms[:, 4]
    got = np.add.reduceat(strain, ends[:-1])
    np.testing.assert_allclose(got, 1.0)


def test_a_gauge_that_ends_at_a_bend_far_from_the_origin():
    """Two points 1e-14 m apart have one x of 5e5 m."""
    fibre = sf2.cable(
        [500100, 500120.2, 500200], [1, 1, 20], spacing=0.1, gauge_length=1.0
    )
    terms, ends = fibre._terms()
    assert np.all(np.isfinite(terms))
    # (from numbers of 5e5 m, the metre is good to 1e-10)
    strain = (terms[:, 0] - 500100) * terms[:, 2] + terms[:, 1] * terms[:, 4]
    np.testing.assert_allclose(np.add.reduceat(strain, ends[:-1]), 1.0, atol=1e-9)
    level = sf2.cable([5e5, 500020.2, 5e5 + 100], 1.0, spacing=0.1, gauge_length=1.0)
    assert np.all(np.isfinite(level._terms()[0]))


def test_what_a_run_takes(caplog):
    m, source = small(), sf2.source(600.0, 100.0, **SHOT)
    needs = sf2.requirements(m, source, RECEIVERS, duration=0.5)
    assert needs["elements"] == 160
    assert needs["traces"] == 4
    assert needs["samples"] == 1 + round((0.38 + 0.5) * 100)
    assert needs["element_steps"] == 160 * needs["steps"]
    assert needs["time_step"] <= 0.3 * m.check()["crossing_time"]
    more = needs["steps"] + 4 * needs["samples"]
    assert needs["memory"] == m.check()["memory"] + 8 * more
    with caplog.at_level(logging.INFO, logger="seis.simulate"):
        patch = sf2.simulate(m, source, RECEIVERS, duration=0.5)
    assert patch.shape == (4, needs["samples"])
    assert "160 elements" in caplog.text
    for name in ("memory", "element_steps"):
        limit = {f"max_{name}": needs[name] - 1}
        with pytest.raises(ValueError, match=f"max_{name}: must be at least"):
            sf2.simulate(m, source, RECEIVERS, duration=0.5, **limit)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"duration": -1.0}, "duration: must be"),
        ({"quantity": "strain"}, "quantity: must be displacement"),
        ({"waves": "P"}, "waves: must be"),
        ({"waves": "SH"}, "makes no SH waves"),
        ({"sampling_rate": 19.0}, "sampling_rate: must be at least twice"),
        ({"absorbing": "left"}, "absorbing: must be some of"),
        ({"absorbing": ["side"]}, "absorbing: must be some of"),
        ({"azimuth": np.nan}, "azimuth: must be finite"),
        ({"channel_prefix": "HHZ"}, "channel_prefix: must be 2"),
        ({"max_memory": 0.0}, "max_memory: must be"),
        ({"sources": []}, "sources: must be one or more"),
        ({"receivers": RECEIVERS.iloc[:0]}, "receivers: must have at least one row"),
        (
            {"receivers": RECEIVERS.assign(x=[900.0, 1300.0], depth=10.0)},
            r"receivers\[1\]: x = 1300, depth = 10 m is not inside the mesh",
        ),
        ({"receivers": RECEIVERS.assign(depth=-1.0)}, r"receivers\[0\]: .*not inside"),
        (
            {"receivers": RECEIVERS.assign(depth=[0.0, np.nan])},
            r"receivers\[1\].depth: must be finite, got nan",
        ),
        (
            {"receivers": RECEIVERS.assign(network="XX", station="A")},
            r"receivers\[1\]: an earlier row has the same codes \(XX.A.\)",
        ),
        (
            {"receivers": sf2.cable([0, 1300], 1.0, spacing=100.0, gauge_length=10.0)},
            r"the cable is not inside the mesh at x = 1210, depth = 1 m",
        ),
        (
            {"sources": [sf2.source(0, 0, **SHOT), sf2.source(0.0, 700.0, **SHOT)]},
            r"sources\[1\]: x = 0, depth = 700 m is not inside the mesh",
        ),
        ({"duration": 1e300}, "must take at most 50000000 steps, got about 1e.303"),
        ({"duration": 1.7e308}, "must take at most 50000000 steps, got about inf"),
        ({"sources": sf2.source(0, 0, **SHOT, delay=-1e300)}, "must take at most"),
        ({"sources": sf2.source(0.0, 0.0, **SHOT, frequency=5.0)}, "at most the mesh"),
        (
            {"sources": sf2.source(0, 0, **SHOT, source_time_function=lambda t: t > 0)},
            "its spectrum above",
        ),
        (
            {"sources": sf2.source(0, 0, **SHOT, source_time_function=lambda t: 1.0)},
            "must return a finite value",
        ),
    ],
)
def test_bad_runs(change, message):
    given = {
        "mesh": small(), "sources": sf2.source(600.0, 100.0, **SHOT),
        "receivers": RECEIVERS, "duration": 0.5,
    }  # fmt: skip
    with pytest.raises(ValueError, match=message):
        sf2.simulate(**(given | change))
    if not set(change) & {"channel_prefix", "max_memory"}:
        with pytest.raises(ValueError, match=message):
            sf2.requirements(**(given | change))


def test_a_message_has_no_long_numbers():
    with pytest.raises(ValueError, match="duration") as error:
        sf2.simulate(small(), sf2.source(0, 0, **SHOT), RECEIVERS, duration=1e300)
    assert len(str(error.value)) < 200


def test_arguments_of_another_kind_are_type_errors():
    shot = sf2.source(0, 0, **SHOT)
    with pytest.raises(TypeError, match="receivers: must be a table"):
        sf2.simulate(small(), shot, [1.0], duration=1.0)
    section = sf2.section(MODEL, x=(0.0, 1200.0), bottom=600.0)
    with pytest.raises(TypeError, match=r"mesh: must be a Mesh, .*, got Section"):
        sf2.simulate(section, shot, RECEIVERS, duration=1.0)
    with pytest.raises(TypeError, match=r"section: must be a Section, .* DataFrame"):
        sf2.mesh(MODEL, max_frequency=5.0)


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_a_missing_code_is_empty(missing):
    receivers = RECEIVERS.assign(station=["A", "B"], network=["XX", missing])
    source = sf2.source(600.0, 100.0, **SHOT)
    patch = sf2.simulate(small(), source, receivers, duration=0.1)
    assert patch.get_array("seed_id").tolist()[::2] == ["XX.A..XXZ", ".B..XXZ"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"force": [0, 0, 1]}, "and not both"),
        ({"moment_tensor": None}, "and not both"),
        ({"moment_tensor": [1.0]}, "moment_tensor: must be 6 finite numbers"),
        ({"x": np.inf}, "x: must be finite"),
        ({"source_time_function": "boxcar"}, "source_time_function: must be ricker"),
        ({"source_time_function": 3}, "must be a name or a function"),
        ({"source_time_function": np.sin, "frequency": 1.0}, "has none of its own"),
        ({"frequency": -1.0}, "frequency: must be"),
    ],
)
def test_bad_sources(change, message):
    with pytest.raises(ValueError, match=message):
        sf2.source(**({"x": 0.0, "depth": 0.0, **SHOT} | change))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"x": [1.0]}, "at least two points"),
        ({"depth": [1.0, 2.0, 3.0]}, "at least two points"),
        ({"x": [0.0, np.nan]}, "must be finite"),
        ({"x": [0.0, 0.0]}, "must not be the same"),
        ({"gauge_length": 200.0}, "gauge_length: must be at most"),
        ({"spacing": 0.0}, "spacing: must be"),
        (
            {"spacing": 1e-9},
            "spacing: must make at most 1000000 channels, got about 9e",
        ),
    ],
)
def test_bad_cables(change, message):
    given = {"x": [0.0, 100.0], "depth": 0.0, "spacing": 10.0, "gauge_length": 10.0}
    with pytest.raises(ValueError, match=message):
        sf2.cable(**(given | change))


def test_a_cable_records_no_sh_waves():
    fibre = sf2.cable([0.0, 100.0], 0.0, spacing=10.0, gauge_length=10.0)
    source = sf2.source(0.0, 0.0, force=[0.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="do not stretch a cable"):
        sf2.simulate(small(), source, fibre, duration=0.1, waves="SH")


@pytest.mark.parametrize("pulse", ["ricker", "gaussian", "step"])
def test_a_function_is_as_good_as_a_name(pulse):
    from seis.simulate.specfem2d.core import _PULSES

    named = sf2.source(600.0, 100.0, **SHOT, source_time_function=pulse, delay=0.1)
    own = sf2.source(
        600.0, 100.0, **SHOT, delay=0.1,
        source_time_function=lambda t: _PULSES[pulse](t, 4.0),
    )  # fmt: skip
    a, b = (sf2.simulate(small(), s, RECEIVERS, duration=0.4) for s in (named, own))
    np.testing.assert_array_equal(a.data, b.data)


def pulse(frequency, name="ricker"):
    from seis.simulate.specfem2d.core import _PULSES

    return lambda t: _PULSES[name](t, frequency)


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize(
    ("delay", "duration"),
    [
        *((d, 0.4) for d in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.8)),
        *((0.0, d) for d in (0.01, 0.02, 0.03, 0.05)),
    ],
)
def test_the_end_of_the_run_may_cut_a_pulse(delay, duration, own):
    pulse_ = {"source_time_function": pulse(4.0)} if own else {}
    late = sf2.source(600.0, 100.0, **SHOT, delay=delay, **pulse_)
    now = sf2.source(500.0, 100.0, **SHOT)
    keys = {"receivers": RECEIVERS, "sampling_rate": 100.0}
    short = sf2.simulate(small(), [now, late], duration=duration, **keys).data
    long = sf2.simulate(small(), [now, late], duration=1.3, **keys).data
    np.testing.assert_array_equal(short, long[:, : short.shape[1]])


@pytest.mark.parametrize(
    "function",
    [
        np.ones_like,
        pulse(1.0),
        pulse(1.0, "gaussian"),
        pulse(1.5, "gaussian"),
        lambda t: np.cos(5 * t),
    ],
    ids=["ones", "1 Hz", "1 Hz bell", "1.5 Hz bell", "cosine"],
)
def test_a_function_that_starts_too_early_is_an_error(function):
    early = sf2.source(600.0, 100.0, **SHOT, source_time_function=function)
    with pytest.raises(ValueError, match="must be 0 when the run begins, at its time"):
        sf2.simulate(small(), early, RECEIVERS, duration=0.5)


def test_a_slow_function_is_shifted_with_the_delay():
    """As the message says; it is then as good as the named one."""
    own = sf2.source(
        600.0, 100.0, **SHOT, delay=-1.2,
        source_time_function=lambda t: pulse(1.0)(t - 1.2),
    )  # fmt: skip
    named = sf2.source(600.0, 100.0, **SHOT, frequency=1.0)
    a, b = (sf2.simulate(small(), s, RECEIVERS, duration=0.5) for s in (own, named))
    shared = min(a.shape[1], b.shape[1])
    off = np.abs(a.data[:, -shared:] - b.data[:, -shared:]).max()
    assert off < 1e-5 * np.abs(b.data).max()


def test_a_jump_at_the_end_of_the_run_is_seen():
    shot = sf2.source(0, 0, **SHOT, source_time_function=lambda t: 1.0 * (t > 0.49))
    with pytest.raises(ValueError, match="its spectrum above"):
        sf2.simulate(small(), shot, RECEIVERS, duration=0.5)


def test_sources_add_up():
    a, b = sf2.source(300.0, 100.0, **SHOT), sf2.source(500.0, 50.0, force=[1e6, 0, 0])
    one, two, both = (
        sf2.simulate(small(), s, RECEIVERS, duration=0.4).data for s in (a, b, [a, b])
    )
    np.testing.assert_allclose(both, one + two, atol=1e-12 * np.abs(both).max())


def _arguments() -> tuple[list, dict]:
    m = small()
    sources = np.array([[600.0, -100.0, 0, 0, 1.0, 0, 0, 0, 0, 0]])
    series = np.random.default_rng(1).normal(size=(1, 60))
    terms = np.array([[700.0, 0.0, 0, 0, 1.0], [900.0, -5.0, 1.0, 0, 0]])
    keys = {
        "quantity": "velocity", "sh": False, "dt": 1e-3, "every": 1,
        "absorbing": [True, True, True, False], "band": [0.4, 40.0, 4.0],
    }  # fmt: skip
    return [*m._arrays(), sources, series, terms, np.array([0, 1, 2])], keys


def test_the_time_functions_are_not_copied():
    args, keys = _arguments()
    out = binding.simulate(*args, **keys, _debug_input_addresses=True)
    series = args[9]
    assert out["_input_addresses"]["series"] == series.__array_interface__["data"][0]


@pytest.mark.parametrize(
    ("where", "value", "message"),
    [
        (0, np.zeros((2, 2)), "x: must have shape"),
        (2, np.zeros((8, 20)), "material: must have dtype int64"),
        (3, np.ones(1), "vp, vs, density, qp, qs: must have the same length"),
        (8, np.zeros((1, 9)), "sources: must have 10 columns"),
        (9, np.zeros((2, 60)), "series: must be contiguous with a row"),
        (9, np.full((1, 60), np.nan), "source time functions"),
        (10, np.zeros((2, 4)), "terms: must have 5 columns"),
        (11, np.array([0, 1, 5]), "offsets"),
        ("quantity", "strain", "quantity: unknown"),
        ("every", 0, "every: must be positive"),
        ("dt", 1.0, "dt: must be at most"),
        ("band", [2.0, 1.0, 1.5], "band high: must be above"),
        ("band", [1.0, 2.0, 0.0], "reference frequency: "),
    ],
)
def test_the_binding_checks_its_input(where, value, message):
    args, keys = _arguments()
    if isinstance(where, str):
        keys[where] = value
    else:
        args[where] = value
    with pytest.raises(ValueError, match=message):
        binding.simulate(*args, **keys)


def test_the_binding_checks_points():
    mesh = small()._arrays()
    x, z = np.array([0.0, 600.0, 1300.0, np.nan]), np.array([0.0, -600.0, 0.0, 0.0])
    assert binding.inside(*mesh, x, z).tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="px and pz: must have the same length"):
        binding.inside(*mesh, x, z[:2])


_THREADS = """
import hashlib
from test_specfem2d_api import RECEIVERS, SHOT, sf2, small

fibre = sf2.cable([100.0, 1000.0], 0.0, spacing=2.0, gauge_length=10.0)
for receivers, waves in ((RECEIVERS, "P-SV"), (RECEIVERS, "SH"), (fibre, "P-SV")):
    push = {"force": [0.0, 1.0, 0.0]} if waves == "SH" else SHOT
    p = sf2.simulate(
        small(), sf2.source(600.0, 100.0, **push), receivers, duration=0.4, waves=waves
    )
    print(hashlib.sha256(p.data.tobytes()).hexdigest())
"""


def test_results_do_not_depend_on_the_threads():
    digests = {
        subprocess.run(
            [sys.executable, "-c", _THREADS],
            env={
                **os.environ,
                "RAYON_NUM_THREADS": n,
                "PYTHONPATH": os.path.dirname(__file__),
            },
            capture_output=True, text=True, check=True,
        ).stdout
        for n in ("1", "2", "5")
    }  # fmt: skip
    assert len(digests) == 1
    assert len(digests.pop().split()) == 3


def sea(**quality) -> sf2.Mesh:
    model = pd.DataFrame(
        {"depth": [0.0, 200.0], "vp": [1500.0, 3000.0], "vs": [0.0, 1700.0]}
    ).assign(density=[1000.0, 2300.0], **quality)
    return sf2.mesh(sf2.section(model, x=(0.0, 1500.0), bottom=800.0), max_frequency=10)


def test_water():
    mesh = sea()
    # rows as high as the slowest wave of each layer needs
    rows = -np.diff(-mesh.depth[:, 0])
    assert rows[0] == 100.0 and rows[-1] == pytest.approx(600 / 6)
    receivers = pd.DataFrame({"x": [900.0], "depth": [50.0]})
    # an explosion is one along any azimuth
    shot = sf2.source(500.0, 60.0, moment_tensor=[1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    keys = {"duration": 0.5, "quantity": "pressure"}
    one, two = (
        sf2.simulate(mesh, shot, receivers, azimuth=a, **keys) for a in (90, 37)
    )
    np.testing.assert_array_equal(one.data, two.data)
    assert one.shape[0] == 1 and one.attrs["data_units"] == "Pa"
    assert one.attrs["data_type"] == "pressure"
    push = sf2.source(500.0, 60.0, force=[0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="only an explosion"):
        sf2.simulate(mesh, push, receivers, **keys)
    with pytest.raises(ValueError, match="pressure is recorded in fluids"):
        sf2.simulate(mesh, shot, receivers.assign(depth=500.0), **keys)
    with pytest.raises(ValueError, match="SH waves have no pressure"):
        sf2.simulate(
            mesh,
            shot.__class__(**{**shot.__dict__, "force": np.ones(3)}),
            receivers,
            waves="SH",
            **keys,
        )


def test_quality_factors():
    lossy = sea(qp=[np.inf, 80.0], qs=[np.inf, 40.0])
    assert lossy.materials["qs"].tolist() == [np.inf, 40.0]
    assert lossy.check()["memory"] > sea().check()["memory"]
    receivers = pd.DataFrame({"x": [900.0], "depth": [500.0]})
    push = sf2.source(500.0, 500.0, force=[0.0, 0.0, 1.0])
    default = sf2.simulate(lossy, push, receivers, duration=0.5).data
    # the velocities hold at 10 Hz / 2.5
    same = sf2.simulate(lossy, push, receivers, duration=0.5, reference_frequency=4.0)
    np.testing.assert_array_equal(default, same.data)
    other = sf2.simulate(lossy, push, receivers, duration=0.5, reference_frequency=20.0)
    assert np.abs(other.data - default).max() > 0.01 * np.abs(default).max()
    with pytest.raises(ValueError, match="reference_frequency: must be where"):
        sf2.simulate(lossy, push, receivers, duration=0.5, reference_frequency=50.0)
    with pytest.raises(ValueError, match="too high for qs"):
        bad = sea(qp=[np.inf, 500.0], qs=[np.inf, 40.0])
        sf2.simulate(bad, push, receivers, duration=0.5)
    with pytest.raises(ValueError, match="too low for 3 Zener bodies"):
        bad = sea(qp=[np.inf, 0.5], qs=[np.inf, 0.5])
        sf2.simulate(bad, push, receivers, duration=0.5)


ROCK = velocity.layered_model(
    [0.0, 300.0], [1800.0, 3000.0], [900.0, 1700.0], density=[1900.0, 2300.0]
)
KEYS = {"x": (0.0, 2000.0), "bottom": 1000.0}


def line(*depth, x=(0.0, 1000.0, 2000.0)) -> pd.DataFrame:
    return pd.DataFrame({"x": x, "depth": depth})


def test_lines():
    section = sf2.section(
        ROCK, **KEYS, surface=line(0.0, -50.0, 0.0), interfaces={1: line(200, 300, 350)}
    )
    mesh = sf2.mesh(section, max_frequency=10.0)
    np.testing.assert_allclose(mesh.surface([0.0, 500.0, 1000.0]), [0.0, -25.0, -50.0])
    top = np.argmax(mesh.material[:, 0] == 1)
    want = np.interp(mesh.x[0], [0.0, 1000.0, 2000.0], [200.0, 300.0, 350.0])
    np.testing.assert_allclose(mesh.depth[top], want)
    # receivers without a depth are on the surface
    receivers = pd.DataFrame({"x": [400.0, 1000.0]})
    patch = sf2.simulate(
        mesh, sf2.source(700.0, 100.0, **SHOT), receivers, duration=0.1
    )
    np.testing.assert_allclose(patch.get_array("depth"), [-20.0, -20.0, -50.0, -50.0])


@pytest.mark.parametrize(
    ("more", "error", "message"),
    [
        ({"surface": [0.0, 1.0]}, TypeError, "surface: must be a table"),
        (
            {"surface": line(0, 0, 0, x=[0, 5, 5])},
            ValueError,
            "surface: x must increase",
        ),
        ({"surface": line(0, 0, 0, x=[0, 5, 9])}, ValueError, "surface: must reach"),
        ({"surface": line(0, np.nan, 0)}, ValueError, "surface: must be at least two"),
        (
            {"interfaces": {0: line(0, 0, 0)}},
            ValueError,
            "numbers of layers from 1 to 1",
        ),
        ({"interfaces": {1: line(100, -1, 9)}}, ValueError, "layer 0 must have some"),
        (
            {"interfaces": {1: line(100, 999, 1001)}},
            ValueError,
            "bottom: must be below",
        ),
        ({"bodies": [1.0]}, TypeError, r"bodies: must be a sequence of body\(\)"),
    ],
)
def test_bad_lines(more, error, message):
    with pytest.raises(error, match=message):
        sf2.section(ROCK, **KEYS, **more)


@pytest.mark.parametrize(
    ("x", "depth", "more", "message"),
    [
        ([0, 1], [0, 1], {}, "at least three points"),
        ([0, 1, 2], [0, 1, np.inf], {}, "must be finite"),
        ([0, 1, 1], [0, 1, 1], {}, "neighbouring points"),
        ([0, 1, 1], [0, 1, 2], {"vp": 3000.0}, "give all of them, or none"),
        ([0, 1, 1], [0, 1, 2], {"qp": 30.0}, "a cavity has none"),
        (
            [0, 1, 1],
            [0, 1, 2],
            {"vp": 1e3, "vs": 1.1e3, "density": 1e3},
            "smaller than",
        ),
    ],
)
def test_bad_bodies(x, depth, more, message):
    with pytest.raises(ValueError, match=message):
        sf2.body(x, depth, **more)


SOIL = {"vp": 1500.0, "vs": 800.0, "density": 1800.0}


def area(mesh, material) -> float:
    c = np.array([mesh.x, mesh.depth])
    one, two = c[:, 1:, 1:] - c[:, :-1, :-1], c[:, 1:, :-1] - c[:, :-1, 1:]
    return float(
        0.5 * np.abs(one[0] * two[1] - one[1] * two[0])[mesh.material == material].sum()
    )


def test_a_box_is_met_exactly():
    box = sf2.body([610, 1170, 1170, 610], [410, 410, 730, 730], **SOIL)
    mesh = sf2.mesh(sf2.section(ROCK, **KEYS, bodies=[box]), max_frequency=10.0)
    assert area(mesh, 2) == pytest.approx(560 * 320, rel=1e-9)
    # no element is so slim that the steps get much shorter
    flat = sf2.mesh(sf2.section(ROCK, **KEYS), max_frequency=10.0)
    assert mesh.check()["crossing_time"] > 0.2 * flat.check()["crossing_time"]


def test_bodies():
    around = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    basin = sf2.body([300, 700, 1200, 1700], [-40, 240, 200, -40], **SOIL)
    tunnel = sf2.body(900 + 60 * np.cos(around), 110 + 60 * np.sin(around))
    water = sf2.body([1400, 1900, 1900, 1400], [500, 500, 800, 800], vp=1500, vs=0,
                     density=1000, qp=50.0)  # fmt: skip
    section = sf2.section(ROCK, **KEYS, bodies=[basin, tunnel, water])
    mesh = sf2.mesh(section, max_frequency=10.0)
    assert mesh.materials["vs"].tolist() == [900.0, 1700.0, 800.0, 0.0]
    assert mesh.materials["qp"].tolist() == [np.inf, np.inf, np.inf, 50.0]
    assert area(mesh, -1) == pytest.approx(np.pi * 60**2, rel=0.05)
    assert area(mesh, 3) == pytest.approx(500 * 300, rel=0.01)
    # the section's own sides and lines stay
    np.testing.assert_array_equal(mesh.depth[0], 0.0)
    np.testing.assert_array_equal(mesh.x[:, 0], 0.0)
    np.testing.assert_array_equal(mesh.depth[-1], 1000.0)
    receivers = pd.DataFrame({"x": [900.0]})
    shot = sf2.source(1000.0, 400.0, **SHOT)
    assert np.abs(sf2.simulate(mesh, shot, receivers, duration=0.4).data).max() > 0
    with pytest.raises(ValueError, match="not inside the mesh"):
        sf2.simulate(mesh, shot, receivers.assign(depth=110.0), duration=0.1)


def test_a_slanted_dyke_and_specks():
    # a dyke along the diagonal of the elements, which no block fits
    dyke = sf2.body([500, 620, 1400, 1280], [900, 900, 350, 350], **SOIL)
    # smaller than an element, and beside the section
    speck = sf2.body([700, 701, 701], [150, 150, 151], **SOIL)
    outside = sf2.body([3000, 3100, 3100], [150, 150, 250], **SOIL)
    section = sf2.section(ROCK, **KEYS, bodies=[dyke, speck, outside])
    mesh = sf2.mesh(section, max_frequency=10.0)
    assert area(mesh, 2) == pytest.approx(120 * 550, rel=0.1)
    assert len(mesh.materials) == 5 and not np.isin(mesh.material, [3, 4]).any()
