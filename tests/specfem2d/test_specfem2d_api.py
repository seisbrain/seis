"""The interface of `seis.simulate.specfem2d`: models, meshes, checks, output."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path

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
CABLE = sf2.cable([700.0, 900.0], 1.0, spacing=10.0, gauge_length=10.0)


def small(**more) -> sf2.Mesh:
    section = sf2.section(MODEL, x_min=0.0, x_max=1200.0, depth_max=600.0)
    return sf2.mesh(section, **{"frequency_max": 10.0, **more})


def test_a_mesh_follows_the_layers():
    m = small()
    assert m.material.shape == (4 + 4, 20)
    assert m.x.shape == m.depth.shape == (9, 21)
    np.testing.assert_allclose(
        m.depth[:, 0], [0, 50, 100, 150, 200, 300, 400, 500, 600]
    )
    assert m.material[3, 0] == 0
    assert m.material[4, 0] == 1
    size = m._check()
    assert size["elements"] == 160
    assert size["resolved_frequency"] == pytest.approx(900.0 / 60.0)
    assert not m.x.flags.writeable


def test_the_default_mesh():
    fine = small(elements_per_wavelength=1.5)
    np.testing.assert_array_equal(small().x, fine.x)
    sh, psv = (small()._check(sh=w)["memory"] for w in (True, False))
    assert sh < psv == small()._check()["memory"]


def test_a_coarse_mesh_is_an_error():
    m = small()
    with pytest.raises(ValueError, match=r"must be at most 15 Hz, got 16"):
        sf2.Mesh(m.x, m.depth, m.material, m.materials, frequency_max=16.0)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"frequency_max": 0.0}, "frequency_max: must be"),
        ({"frequency_max": 1e6}, "at most 4000000 elements"),
        ({"elements_per_wavelength": 0.9}, "must be at least 1"),
    ],
)
def test_bad_meshes(change, message):
    with pytest.raises(ValueError, match=message):
        small(**change)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"x_max": 0.0}, "x_min: must be below x_max, got 0.0 and 0.0"),
        ({"x_min": np.nan}, "x_min: must be finite, got nan"),
        ({"depth_max": 200.0}, "depth_max: must be below"),
        ({"velocity_model": MODEL.drop(columns="density")}, "it has no density"),
        ({"velocity_model": MODEL.assign(vs=[-1.0, 900.0])}, "must be positive"),
    ],
)
def test_bad_sections(change, message):
    given = {"x_min": 0.0, "x_max": 1200.0, "depth_max": 600.0}
    given["velocity_model"] = MODEL
    with pytest.raises(ValueError, match=message):
        sf2.section(**(given | change))


def test_a_patch_of_receivers():
    receivers = RECEIVERS.assign(station=["A", "B"], network="XX")
    patch = sf2.simulate(
        small(), sf2.source(600.0, 100.0, **SHOT), receivers, duration=0.5,
        sampling_rate=50.0, settings={"time": "2020-01-01"},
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
    assert needs["time_step"] <= 0.3 * m._check()["crossing_time"]
    more = needs["steps"] + 4 * needs["samples"]
    assert needs["memory"] > m._check()["memory"] + 8 * more
    with caplog.at_level(logging.INFO, logger="seis.simulate"):
        patch = sf2.simulate(m, source, RECEIVERS, duration=0.5)
    assert patch.shape == (4, needs["samples"])
    assert "160 elements" in caplog.text
    limit = needs["memory"] - 1
    with pytest.raises(ValueError, match="max_memory: must be at least"):
        sf2.simulate(m, source, RECEIVERS, duration=0.5, settings={"max_memory": limit})


#: Where another process finds this file, and seis where this one does.
_PATH = os.pathsep.join([os.path.dirname(__file__), *sys.path])

_MEMORY = """
import numpy as np, pandas as pd
from test_specfem2d_api import MODEL, sf2, small

def field(name):
    with open("/proc/self/status") as f:
        return next(int(l.split()[1]) for l in f if l.startswith(name)) * 1024

m = sf2.Mesh([[0, 200.0]] * 2, [[0, 0], [0.1, 0.1]], [[0]], small().materials, 4.0)
push = {"force": [0.0, 0.0, 1.0]}
def smooth(n):
    values = np.sin(np.pi * np.arange(n + 1) / n) ** 2
    return {"source_time_function": values, "sampling_rate": float(n)}

own, long = smooth(1000), smooth(2_000_000)
one = pd.DataFrame({"x": [110.0], "depth": [0.0]})
bent = sf2.cable(np.linspace(0, 200, 5001), 0.0, spacing=1.0, gauge_length=100.0)
layers = sf2.section(MODEL, x_min=0, x_max=2000, depth_max=250.0)
thin = sf2.mesh(layers, frequency_max=30.0)
slope = sf2.cable([1.0, 1999.0], [10.0, 90.0], spacing=0.1, gauge_length=30.0)
for m, shot, receivers, duration in (
    (m, sf2.source(50.0, 0.0, **push), one, 1e-3),  # (loads what is needed)
    (m, sf2.source(50.0, 0.0, **push, **own), bent, 1e-3),
    (thin, sf2.source(50.0, 0.0, **push, **own), slope, 1e-3),
    (m, sf2.source(50.0, 0.0, **push, **own), one, 5.0),
    (m, sf2.source(50.0, 0.0, **push, **long), one, 1e-3),
):
    keys = {"duration": duration, "sampling_rate": 1e3}
    needs = sf2.requirements(m, shot, receivers, **keys)["memory"]
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")  # (the peak begins anew)
    before = field("VmRSS")
    sf2.simulate(m, shot, receivers, **keys)
    print(needs, field("VmHWM") - before)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_the_memory_of_a_run_is_what_was_said():
    """Most of it is not the mesh: many bends in every gauge, a cable that
    slopes, many steps, and many samples of a source time function."""
    out = subprocess.run(
        [sys.executable, "-c", _MEMORY],
        env={**os.environ, "PYTHONPATH": _PATH},
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    for line in out.splitlines()[1:]:
        said, was = map(int, line.split())
        # (it may be more than is taken, not much less)
        assert 30e6 < said < 10 * was + 50e6 and was < said, out


def test_a_flat_mesh_takes_a_block_in_each_strip():
    """Of 8 elements, however few are used."""
    model = velocity.layered_model([0.0], [1800.0], [900.0], density=[2000.0])
    flat = sf2.mesh(
        sf2.section(model, x_min=0.0, x_max=3840.0, depth_max=60.0), frequency_max=10
    )
    assert flat.material.shape == (1, 64)
    assert flat._check()["memory"] > 64 * 8 * 25 * 6 * 8


def test_the_code_of_the_guide_runs():
    guide = Path(__file__).parents[2] / "docs" / "user_guide" / "specfem2d.qmd"
    blocks = re.findall(r"```\{python\}\n(.*?)```", guide.read_text("utf-8"), re.DOTALL)
    assert len(blocks) > 4
    names: dict = {}
    for block in blocks:
        if "matplotlib" not in block:
            exec(block, names)


def test_a_run_too_large_is_refused_before_anything_large_is_made(monkeypatch):
    from seis.simulate.specfem2d import core

    def never(*_, **__):
        raise AssertionError("made before the check")

    shot = samples(pulse(4.0), -0.5, 0.5)
    fibre = sf2.cable(np.linspace(0, 1200, 3001), 0.0, spacing=1.0, gauge_length=600.0)
    keys = {"duration": 0.1, "settings": {"max_memory": 100e6}}
    for owner, name in (
        (sf2.Cable, "_terms"), (sf2.Cable, "_gauges"), (core, "_series"),
        (core, "_check_samples"), (core, "_stations"),
    ):  # fmt: skip
        monkeypatch.setattr(owner, name, never)
    with pytest.raises(ValueError, match="max_memory: must be at least"):
        sf2.simulate(small(), shot, fibre, **keys)
    # requirements() counts any run without making it
    monkeypatch.setattr(core, "_check_samples", lambda *_: None)
    many = pd.DataFrame({"x": np.linspace(0, 1200, 500), "depth": 0.0})
    monkeypatch.setattr(core, "_stations", lambda *_: {})
    fine = sf2.cable([0, 1200], 0.0, spacing=1e-9, gauge_length=10.0)
    points = sf2.grid(np.arange(1e4), np.arange(1e4), component="Z")
    for receivers, duration in ((many, 1e300), (fine, 0.1), (points, 0.1)):
        needs = sf2.requirements(
            small(), shot, receivers, duration=duration, sampling_rate=100.0
        )
        assert needs["memory"] > 1e11


@pytest.mark.parametrize("gauge", [0.3, 1.0, 7.0, 50.0])
def test_the_pieces_of_a_cable_are_estimated_before_they_are_made(gauge):
    at = np.sort(np.random.default_rng(3).uniform(0, 100, 400))
    fibre = sf2.cable(at, 2 + np.sin(at), spacing=1.0, gauge_length=gauge)
    shot = sf2.source(50.0, 10.0, **SHOT)
    keys = {"sampling_rate": 30.0, "duration": 0.1}
    needs = sf2.requirements(small(), shot, fibre, **keys)["memory"]
    level = sf2.cable([0.0, 100.0], 1.0, spacing=1.0, gauge_length=gauge)
    straight = sf2.requirements(small(), shot, level, **keys)["memory"]
    bends = len(fibre._terms()[0]) - len(level._terms()[0])
    assert needs - straight == pytest.approx(1000 * bends, rel=0.25)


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
        ({"settings": {"channel_prefix": "HHZ"}}, "channel_prefix: must be 2"),
        (
            {"receivers": CABLE, "settings": {"channel_prefix": "HH"}},
            r"'channel_prefix' has no effect with a cable\(\) or a grid\(\)",
        ),
        ({"settings": {"max_memory": 0.0}}, "max_memory: must be"),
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
            r"the cable: x = 1250, depth = 1 m is not inside the mesh",
        ),
        (
            {"sources": [sf2.source(0, 0, **SHOT), sf2.source(0.0, 700.0, **SHOT)]},
            r"sources\[1\]: x = 0, depth = 700 m is not inside the mesh",
        ),
        ({"duration": 1e300}, "max_memory: must be at least"),
        (
            {"sources": sf2.source(0, 0, **SHOT, delay=-1e300)},
            "max_memory: must be at least",
        ),
        ({"sources": sf2.source(0.0, 0.0, **SHOT, frequency=5.0)}, "at most the mesh"),
        (
            {"receivers": RECEIVERS.assign(sta="A")},
            r"^receivers: there is no column station; is it `sta`\?$",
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
    if "settings" not in change and not message.startswith("max_memory"):
        with pytest.raises(ValueError, match=message):
            sf2.requirements(**(given | change))


def test_a_message_has_no_long_numbers():
    with pytest.raises(ValueError, match="max_memory") as error:
        sf2.simulate(small(), sf2.source(0, 0, **SHOT), RECEIVERS, duration=1e300)
    assert len(str(error.value)) < 200


def test_arguments_of_another_kind_are_type_errors():
    shot = sf2.source(0, 0, **SHOT)
    with pytest.raises(TypeError, match="must be a name or samples, got a function"):
        sf2.source(0, 0, **SHOT, source_time_function=np.sin)
    with pytest.raises(TypeError, match="receivers: must be a table"):
        sf2.simulate(small(), shot, [1.0], duration=1.0)
    section = sf2.section(MODEL, x_min=0.0, x_max=1200.0, depth_max=600.0)
    with pytest.raises(TypeError, match=r"mesh: must be a Mesh, .*, got Section"):
        sf2.simulate(section, shot, RECEIVERS, duration=1.0)
    with pytest.raises(TypeError, match=r"section: must be a Section, .* DataFrame"):
        sf2.mesh(MODEL, frequency_max=5.0)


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
        ({"source_time_function": 3.0}, "must be a row of finite samples"),
        ({"source_time_function": [0.0, np.nan]}, "must be a row of finite samples"),
        ({"source_time_function": [0.0, 0.0]}, "not all 0"),
        ({"source_time_function": [0.0, 1.0]}, "samples need a sampling_rate"),
        (
            {"source_time_function": [0.0, 1.0], "sampling_rate": -1.0},
            "sampling_rate: must be",
        ),
        ({"source_time_function": [0.0, 1.0], "frequency": 1.0}, "none of their own"),
        ({"sampling_rate": 100.0}, "are for samples, not for a name"),
        ({"start": -1.0}, "are for samples, not for a name"),
        ({"start": np.nan}, "start: must be finite"),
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


def samples(function, start, stop, rate=100.0, **more) -> sf2.Source:
    """A source with samples of a function from ``start`` to ``stop``."""
    n = round((stop - start) * rate) + 1
    values = function(start + np.arange(n) / rate)
    return sf2.source(
        600.0, 100.0, **SHOT, source_time_function=values, sampling_rate=rate,
        start=start, **more,
    )  # fmt: skip


def pulse(frequency, name="ricker"):
    from seis.simulate.specfem2d.core import _PULSES

    return lambda t: _PULSES[name](t, frequency)


def largest_difference(a, b) -> float:
    """Over the samples that both have at the end, relative."""
    n = min(a.shape[1], b.shape[1])
    a, b = a.data[:, -n:], b.data[:, -n:]
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize(
    ("rate", "most"), [(1000.0, 1e-6), (200.0, 1e-5), (100.0, 1e-3)]
)
@pytest.mark.parametrize("name", ["ricker", "gaussian", "step"])
def test_samples_are_as_good_as_a_name(name, rate, most):
    named = sf2.source(600.0, 100.0, **SHOT, source_time_function=name, delay=0.11)
    own = samples(pulse(4.0, name), -0.5, 0.5, rate, delay=0.11)
    a, b = (sf2.simulate(small(), s, RECEIVERS, duration=0.6) for s in (own, named))
    assert largest_difference(a, b) < most


def test_samples_that_begin_early_make_the_run_begin_early():
    """No part of a time function is ever lost."""
    early = samples(lambda t: pulse(4.0)(t + 0.8) + pulse(4.0)(t), -1.3, 0.5)
    parts = [sf2.source(600.0, 100.0, **SHOT, delay=d) for d in (-0.8, 0.0)]
    a, b = (sf2.simulate(small(), s, RECEIVERS, duration=0.5) for s in (early, parts))
    assert a.get_array("time")[0] == np.datetime64("1969-12-31T23:59:58.700", "ns")
    assert largest_difference(a, b) < 1e-4
    # also one whose value is 0 where a named pulse of 4 Hz would begin
    f = 1 / (np.sqrt(2) * np.pi * 0.38)
    a, b = (
        sf2.simulate(small(), s, RECEIVERS, duration=0.5)
        for s in (
            samples(pulse(f), -3.0, 3.0),
            sf2.source(600.0, 100.0, **SHOT, frequency=f),
        )
    )
    assert largest_difference(a, b) < 1e-4


def test_samples_that_begin_late_are_0_before():
    late = samples(pulse(4.0), -0.5, 0.5, delay=0.6)
    now = sf2.source(500.0, 100.0, **SHOT)
    named = sf2.source(600.0, 100.0, **SHOT, delay=0.6)
    a, b = (
        sf2.simulate(small(), [now, s], RECEIVERS, duration=0.8) for s in (late, named)
    )
    assert a.shape == b.shape
    assert largest_difference(a, b) < 1e-4


def test_the_last_sample_is_kept():
    """Half of a smooth step stays there."""
    half = samples(lambda t: 0.5 * pulse(4.0, "step")(t), -0.5, 0.5)
    whole = sf2.source(600.0, 100.0, **SHOT, source_time_function="step")
    keys = {"duration": 2.0, "quantity": "displacement"}
    a, b = (sf2.simulate(small(), s, RECEIVERS, **keys) for s in (half, whole))
    n = min(a.shape[1], b.shape[1])
    np.testing.assert_allclose(
        2 * a.data[:, -n:], b.data[:, -n:], atol=1e-4 * np.abs(b.data).max()
    )


@pytest.mark.parametrize(
    "function",
    [
        np.ones_like,
        lambda t: 1.0 * (t > 0),
        lambda t: pulse(4.0)(t + 0.5),  # its peak at the first sample
        lambda t: pulse(4.0, "gaussian")(t) * np.cos(2 * np.pi * 30 * t),
        pulse(8.0),
    ],
    ids=["ones", "jump", "cut", "30 Hz", "8 Hz"],
)
def test_samples_too_fast_for_the_mesh_are_an_error(function):
    source = samples(function, -0.5, 0.5)
    for go in (sf2.simulate, sf2.requirements):
        # (however long the run is)
        for duration in (0.01, 0.5, 2.0):
            with pytest.raises(
                ValueError,
                match=r"sources\[0\].source_time_function: .* got [\d.]+ of it; low",
            ):
                go(small(), source, RECEIVERS, duration=duration)


@pytest.mark.parametrize("more", [0, 1, 2, 500])
def test_zeros_after_a_pulse_do_not_change_its_spectrum(more):
    t = np.arange(200) / 100
    fast = np.hanning(200) * np.cos(2 * np.pi * 9.3 * (t - t.mean()))
    source = sf2.source(
        600.0, 100.0, **SHOT,
        source_time_function=np.append(fast, np.zeros(more)), sampling_rate=100.0,
    )  # fmt: skip
    with pytest.raises(
        ValueError, match=r"less than 0\.1 of the peak .* got 0\.25 of it"
    ):
        sf2.requirements(small(), source, RECEIVERS, duration=0.5)


def test_nothing_moves_before_the_first_sample():
    bell = {"source_time_function": np.hanning(31), "sampling_rate": 100.0}
    push = sf2.source(600.0, 100.0, force=[0.0, 0.0, 1.0], delay=0.3, **bell)
    beside = pd.DataFrame({"x": [620.0], "depth": [100.0]})
    keys = {"duration": 0.8, "quantity": "acceleration", "sampling_rate": 200.0}
    patch = sf2.simulate(small(), push, beside, **keys)
    early = patch.get_array("time") <= np.datetime64(300, "ms")
    assert early.sum() == 61
    assert not patch.data[:, early].any()


def test_samples_too_far_apart_are_an_error():
    source = samples(pulse(4.0), -0.5, 0.5, 99.0)
    with pytest.raises(
        ValueError, match=r"a rate of at least 100 Hz, 10 times .* got 99 Hz"
    ):
        sf2.simulate(small(), source, RECEIVERS, duration=0.5)


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize(
    ("delay", "duration"),
    [
        *((d, 0.4) for d in (0.3, 0.4, 0.5, 0.6, 0.8, 1.1, 5.0)),
        *((0.0, d) for d in (0.01, 0.02, 0.05)),
    ],
)
def test_the_end_of_the_run_may_cut_a_pulse(delay, duration, own):
    if own:
        late = samples(pulse(4.0), -0.5, 0.5, delay=delay)
    else:
        late = sf2.source(600.0, 100.0, **SHOT, delay=delay)
    now = sf2.source(500.0, 100.0, **SHOT)
    keys = {"receivers": RECEIVERS, "sampling_rate": 100.0}
    short = sf2.simulate(small(), [now, late], duration=duration, **keys).data
    long = sf2.simulate(small(), [now, late], duration=1.3, **keys).data
    np.testing.assert_array_equal(short, long[:, : short.shape[1]])


@pytest.mark.parametrize("run", [sf2.simulate, sf2.requirements])
@pytest.mark.parametrize(("delays", "first"), [([5.0], 0), ([6.0, 5.0], 1)])
def test_a_run_that_ends_before_the_first_pulse_is_refused(run, delays, first):
    late = [sf2.source(600.0, 100.0, **SHOT, delay=d) for d in delays]
    message = rf"duration: must be more than 4.625 s, .*sources\[{first}\]; .*got 4.6$"
    with pytest.raises(ValueError, match=message):
        run(small(), late, RECEIVERS, duration=4.6)
    run(small(), late, RECEIVERS, duration=4.7)


@pytest.mark.parametrize("rate", [100.0, 300.0, 1024.0, 77.123, 1000 / 7])
@pytest.mark.parametrize("time", ["1970-01-01", "2024-05-06T07:08:09.123456789"])
def test_a_sample_is_at_time_zero(rate, time):
    source = sf2.source(600.0, 100.0, **SHOT)
    patch = sf2.simulate(
        small(),
        source,
        RECEIVERS,
        duration=0.3,
        sampling_rate=rate,
        settings={"time": time},
    )
    zero = np.datetime64(time, "ns")
    assert patch.select(time=(zero, zero)).shape == (4, 1)
    labels = (patch.get_array("time") - zero).astype(np.int64)
    before = int(np.flatnonzero(labels == 0)[0])
    want = (np.arange(len(labels)) - before) * 1e9 / rate
    assert np.abs(labels - want).max() < 1.01
    # (time zero is the peak of the pulse, `before` steps after the start)
    assert before == np.ceil(0.375 * rate)


def test_a_moment_that_pushes_only_across_makes_no_waves():
    """What is left of it when it is turned into the section is rounding."""
    across = sf2.source(600.0, 100.0, moment_tensor=[0, 1e18, 0, 0, 0, 0])
    for waves in ("SH", "P-SV"):
        with pytest.raises(ValueError, match=f"makes no {waves} waves"):
            sf2.simulate(small(), across, RECEIVERS, duration=0.1, waves=waves)


def test_a_source_a_hair_above_a_boundary_is_in_the_upper_layer():
    def record(depth):
        source = sf2.source(610.0, depth, moment_tensor=[1.0, 0, 0, 0, 0, 0])
        return sf2.simulate(small(), source, RECEIVERS, duration=0.5).data

    far, near, on, below = (record(200.0 - by) for by in (1e-3, 1e-7, 0.0, -1e-7))
    assert np.abs(near - far).max() < 1e-3 * np.abs(far).max()
    assert np.abs(on - below).max() < 1e-3 * np.abs(on).max()
    assert np.abs(on - near).max() > 0.1 * np.abs(on).max()


@pytest.mark.parametrize("x", [0.0, 5e5 + 0.1, 4.2e6 + 0.1])
def test_a_cable_has_the_same_channels_everywhere(x):
    for length, spacing, gauge in (
        (20.1, 0.1, 1.0), (0.1, 0.1, 0.1), (1000.0, 1.0, 10.0), (33.3, 0.3, 0.9),
    ):  # fmt: skip
        fibre = sf2.cable([x, x + length], 0.0, spacing=spacing, gauge_length=gauge)
        assert len(fibre.distance) == round((length - gauge) / spacing) + 1
        bent = sf2.cable(
            [x, x + length / 2, x], [0.0, 0.0, 0.0], spacing=spacing, gauge_length=gauge
        )
        assert len(bent.distance) == len(fibre.distance)
        assert np.all(np.isfinite(bent._terms()[0]))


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
        ("dt", 0.301 * small()._check()["crossing_time"], "dt: must be at most"),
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
    assert binding.inside(*mesh, x, z, None).tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="px and pz: must have the same length"):
        binding.inside(*mesh, x, z[:2], None)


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
                "PYTHONPATH": _PATH,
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
    return sf2.mesh(
        sf2.section(model, x_min=0.0, x_max=1500.0, depth_max=800.0), frequency_max=10
    )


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
    for go in (sf2.simulate, sf2.requirements):
        with pytest.raises(ValueError, match="only an explosion can act: moment_ten"):
            go(mesh, push, receivers, **keys)
        with pytest.raises(ValueError, match="depth = 500 m is in rock, and pressure"):
            go(mesh, shot, receivers.assign(depth=500.0), **keys)
    # on the sea floor the pressure is that of the water, the motion of the rock
    floor = receivers.assign(depth=200.0)
    assert sf2.simulate(mesh, shot, floor, **keys).data.any()
    across = sf2.source(500.0, 500.0, force=[0.0, 1.0, 0.0])
    assert sf2.simulate(mesh, across, floor, duration=0.5, waves="SH").data.any()
    # a row of a picture there, a hair below in float32
    deep = sf2.mesh(
        sf2.section(
            pd.DataFrame({"depth": [0.0, 200.1], "vp": [1500.0, 1800.0],
                          "vs": [0.0, 900.0], "density": [1000.0, 2050.0]}),
            x_min=0.0, x_max=1200.0, depth_max=600.0),
        frequency_max=10.0,
    )  # fmt: skip
    rows = np.array([20.0, 200.1, 210.0], dtype=np.float32)
    points = sf2.grid([500.0, 600.0], rows)
    picture = sf2.simulate(deep, shot, points, sampling_rate=50.0, **keys)
    assert np.isnan(picture.data).any(axis=(0, 2)).tolist() == [False, True, True]
    with pytest.raises(ValueError, match="SH waves have no pressure"):
        sf2.simulate(
            mesh,
            sf2.source(500.0, 500.0, force=[0.0, 1.0, 0.0]),
            receivers,
            waves="SH",
            **keys,
        )


def test_quality_factors():
    lossy = sea(qp=[np.inf, 80.0], qs=[np.inf, 40.0])
    assert lossy.materials["qs"].tolist() == [np.inf, 40.0]
    assert lossy._check()["memory"] > sea()._check()["memory"]
    receivers = pd.DataFrame({"x": [900.0], "depth": [500.0]})
    push = sf2.source(500.0, 500.0, force=[0.0, 0.0, 1.0])
    with pytest.raises(
        ValueError, match=r"materials\[1\] \(vp 3000, .* to 124.5675 at"
    ):
        bad = sea(qp=[np.inf, 500.0], qs=[np.inf, 40.0])
        sf2.requirements(bad, push, receivers, duration=0.5)
    # SH waves know nothing of qp
    across = sf2.source(500.0, 500.0, force=[0.0, 1.0, 0.0])
    keys = {"duration": 0.5, "waves": "SH"}
    alone = sf2.simulate(sea(qs=[np.inf, 40.0]), across, receivers, **keys)
    both = sf2.simulate(lossy, across, receivers, **keys)
    np.testing.assert_array_equal(alone.data, both.data)
    with pytest.raises(ValueError, match=r"water \(vs = 0\) is not attenuated"):
        sea(qp=[90.0, 80.0], qs=[np.inf, 40.0])
    with pytest.raises(ValueError, match=r"water \(velocity_s = 0\) is not"):
        sf2.body(
            [0, 1, 1], [0, 1, 2], velocity_p=1500, velocity_s=0, density=1000, qp=50.0
        )
    with pytest.raises(ValueError, match="must be at least 5"):
        bad = sea(qp=[np.inf, 0.5], qs=[np.inf, 0.5])
        sf2.requirements(bad, push, receivers, duration=0.5)


ROCK = velocity.layered_model(
    [0.0, 300.0], [1800.0, 3000.0], [900.0, 1700.0], density=[1900.0, 2300.0]
)
KEYS = {"x_min": 0.0, "x_max": 2000.0, "depth_max": 1000.0}


def line(*depth, x=(0.0, 1000.0, 2000.0)) -> pd.DataFrame:
    return pd.DataFrame({"x": x, "depth": depth})


def test_lines():
    section = sf2.section(
        ROCK, **KEYS, surface=line(0.0, -50.0, 0.0), interfaces={1: line(200, 300, 350)}
    )
    mesh = sf2.mesh(section, frequency_max=10.0)
    np.testing.assert_allclose(mesh.surface([0.0, 500.0, 1000.0]), [0.0, -25.0, -50.0])
    top = np.argmax(mesh.material[:, 0] == 1)
    want = np.interp(mesh.x[0], [0.0, 1000.0, 2000.0], [200.0, 300.0, 350.0])
    np.testing.assert_allclose(mesh.depth[top], want)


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
            "depth_max: must be below",
        ),
        ({"bodies": [1.0]}, TypeError, r"bodies: must be a sequence of body\(\)"),
    ],
)
def test_bad_lines(more, error, message):
    with pytest.raises(error, match=message):
        sf2.section(ROCK, **KEYS, **more)


SOIL = {"velocity_p": 1500.0, "velocity_s": 800.0, "density": 1800.0}


@pytest.mark.parametrize(
    ("x", "depth", "more", "message"),
    [
        ([0, 1], [0, 1], {}, "at least three points"),
        ([0, 1, 2], [0, 1, np.inf], {}, "must be finite"),
        ([0, 1, 1], [0, 1, 1], {}, "neighbouring points"),
        ([0, 1, 1], [0, 1, 2], {"velocity_p": 3000.0}, "give all of them, or none"),
        ([0, 1, 1], [0, 1, 2], {"qp": 30.0}, "a cavity has none"),
        (
            [0, 1, 1],
            [0, 1, 2],
            SOIL | {"velocity_s": 1600.0},
            "^velocity_s: must be smaller than velocity_p",
        ),
        (
            [0, 1, 1],
            [0, 1, 2],
            SOIL | {"velocity_p": 1.5, "velocity_s": 0.8},
            "^velocity_p: must be in m/s",
        ),
    ],
)
def test_bad_bodies(x, depth, more, message):
    with pytest.raises(ValueError, match=message):
        sf2.body(x, depth, **more)


def area(mesh, material) -> float:
    c = np.array([mesh.x, mesh.depth])
    one, two = c[:, 1:, 1:] - c[:, :-1, :-1], c[:, 1:, :-1] - c[:, :-1, 1:]
    return float(
        0.5 * np.abs(one[0] * two[1] - one[1] * two[0])[mesh.material == material].sum()
    )


def test_a_mesh_is_one_line_of_text():
    assert repr(small()) == "<Mesh of 20 x 8 elements, up to 10 Hz>"


def test_a_box_is_met_exactly():
    box = sf2.body([610, 1170, 1170, 610], [410, 410, 730, 730], **SOIL)
    mesh = sf2.mesh(sf2.section(ROCK, **KEYS, bodies=[box]), frequency_max=10.0)
    assert area(mesh, 2) == pytest.approx(560 * 320, rel=1e-9)
    # no element is so slim that the steps get much shorter
    flat = sf2.mesh(sf2.section(ROCK, **KEYS), frequency_max=10.0)
    assert mesh._check()["crossing_time"] > 0.2 * flat._check()["crossing_time"]


def test_a_box_across_an_uneven_layer_is_met_exactly():
    line = pd.DataFrame({"x": [0.0, 2000.0], "depth": [240.0, 360.0]})
    box = sf2.body([600, 1200, 1200, 600], [190, 190, 530, 530], **SOIL)
    section = sf2.section(ROCK, **KEYS, interfaces={1: line}, bodies=[box])
    mesh = sf2.mesh(section, frequency_max=10.0)
    assert area(mesh, 2) == pytest.approx(600 * 340, rel=1e-9)


def test_bodies():
    around = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    basin = sf2.body([300, 700, 1200, 1700], [-40, 240, 200, -40], **SOIL, qp=50.0)
    tunnel = sf2.body(900 + 60 * np.cos(around), 110 + 60 * np.sin(around))
    water = sf2.body([1400, 1900, 1900, 1400], [500, 500, 800, 800],
                     velocity_p=1500, velocity_s=0, density=1000)  # fmt: skip
    section = sf2.section(ROCK, **KEYS, bodies=[basin, tunnel, water])
    mesh = sf2.mesh(section, frequency_max=10.0)
    assert mesh.materials["vs"].tolist() == [900.0, 1700.0, 800.0, 0.0]
    assert mesh.materials["qp"].tolist() == [np.inf, np.inf, 50.0, np.inf]
    assert area(mesh, -1) == pytest.approx(np.pi * 60**2, rel=0.05)
    assert area(mesh, 3) == pytest.approx(500 * 300, rel=0.01)
    # the section's own sides and lines stay
    np.testing.assert_array_equal(mesh.depth[0], 0.0)
    np.testing.assert_array_equal(mesh.x[:, 0], 0.0)
    np.testing.assert_array_equal(mesh.depth[-1], 1000.0)
    receivers = pd.DataFrame({"x": [900.0], "depth": 0.0})
    shot = sf2.source(1000.0, 400.0, **SHOT)
    assert np.abs(sf2.simulate(mesh, shot, receivers, duration=0.4).data).max() > 0
    with pytest.raises(ValueError, match="not inside the mesh"):
        sf2.simulate(mesh, shot, receivers.assign(depth=110.0), duration=0.1)


def test_interfaces_are_numbered():
    with pytest.raises(TypeError, match=r"such as \{1: table\}, got list"):
        sf2.section(ROCK, **KEYS, interfaces=[line(200, 300, 350)])


def test_a_body_touches_only_what_its_outline_does():
    """A tunnel does not come out as a trench, nor two tunnels as one."""

    def cavity(left, right, top, bottom):
        return sf2.body([left, right, right, left], [top, top, bottom, bottom])

    def cut(*bodies, per=1.5):
        section = sf2.section(
            ROCK, x_min=0.0, x_max=200.0, depth_max=350.0, bodies=bodies
        )
        return sf2.mesh(section, frequency_max=60.0, elements_per_wavelength=per)

    shallow = cavity(90.0, 110.0, 4.0, 14.0)
    with pytest.raises(ValueError, match=r"bodies\[0\]: would touch the surface"):
        cut(shallow)
    assert area(cut(shallow, per=3.0), -1) == pytest.approx(200.0, rel=1e-6)
    one, two = cavity(50.0, 90.0, 40.0, 80.0), cavity(93.0, 130.0, 40.0, 80.0)
    with pytest.raises(ValueError, match=r"bodies\[1\]: would touch bodies\[0\]"):
        cut(one, two)
    # a dipping bed of 0.8 m, which a block would make 8 m thick
    hard = {"velocity_p": 3000.0, "velocity_s": 1600.0, "density": 2400.0}
    bed = sf2.body([50, 150, 150, 50], [20, 40, 40.8, 20.8], **hard)
    with pytest.raises(ValueError, match="holds the middle of no element"):
        cut(bed)
    # those that share a wall may
    side = cavity(90.0, 130.0, 40.0, 80.0)
    assert area(cut(one, side), -1) == pytest.approx(3200.0, rel=1e-6)


def test_a_body_of_three_sides():
    """Which no block fits."""
    wedge = sf2.body([600, 1400, 1000], [300, 300, 700], **SOIL)
    mesh = sf2.mesh(sf2.section(ROCK, **KEYS, bodies=[wedge]), frequency_max=10.0)
    assert area(mesh, 2) == pytest.approx(0.5 * 800 * 400, rel=0.1)


def test_a_soft_zone_that_dips():
    """Its elements must be shorter than those of the rock around it."""
    zone = sf2.body([600, 785, 1102, 917], [350, 350, 900, 900], **SOIL)
    section = sf2.section(ROCK, **KEYS, bodies=[zone])
    mesh = sf2.mesh(section, frequency_max=10.0)
    assert area(mesh, 2) == pytest.approx(185 * 550, rel=0.02)


def test_a_slanted_dyke():
    """Along the diagonal of the elements, which no block fits."""
    dyke = sf2.body([500, 700, 1400, 1200], [900, 900, 350, 350], **SOIL)
    section = sf2.section(ROCK, **KEYS, bodies=[dyke])
    mesh = sf2.mesh(section, frequency_max=10.0)
    assert area(mesh, 2) == pytest.approx(200 * 550, rel=0.1)
    # smaller than an element, and beside the section
    speck = sf2.body([700, 701, 701], [150, 150, 151], **SOIL)
    square = sf2.body([700, 701, 701, 700], [150, 150, 151, 151], **SOIL)
    outside = sf2.body([3000, 3100, 3100], [150, 150, 250], **SOIL)
    for lost in (speck, square, outside):
        section = sf2.section(ROCK, **KEYS, bodies=[dyke, lost])
        with pytest.raises(ValueError, match=r"bodies\[1\]: holds the middle of no"):
            sf2.mesh(section, frequency_max=10.0)


def test_a_body_that_comes_out_wrong_is_refused():
    def cut(*bodies, per=1.5):
        section = sf2.section(ROCK, **KEYS, bodies=bodies)
        return sf2.mesh(section, frequency_max=10.0, elements_per_wavelength=per)

    # a bed thinner than an element
    bed = sf2.body([1350, 830, 820, 1030], [650, 680, 630, 620], **SOIL)
    with pytest.raises(ValueError, match=r"bodies\[0\]: .* a quarter of its area"):
        cut(bed)
    assert area(cut(bed, per=3.0), 2) == pytest.approx(17900, rel=0.02)
    # the tunnel in it takes all elements of a lining
    around = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    x, depth = np.cos(around), np.sin(around)
    lining = sf2.body(1000 + 150.3 * x, 600 + 150.3 * depth, **SOIL)
    tunnel = sf2.body(1000 + 150 * x, 600 + 150 * depth)
    with pytest.raises(ValueError, match=r"bodies\[0\]: would be 0 elements, with"):
        cut(lining, tunnel)
    # what a later body covers does not count, be it a part or all of it
    upper = sf2.body([500, 1500, 1500, 500], [300, 300, 530, 530], **SOIL)
    stiff = {"velocity_p": 3000.0, "velocity_s": 1700.0, "density": 2300.0}
    lower = sf2.body([500, 1500, 1500, 500], [460, 460, 800, 800], **stiff)
    assert area(cut(upper, lower), 2) == pytest.approx(1000 * 160, rel=0.01)
    assert area(cut(upper, upper), 3) == pytest.approx(1000 * 230, rel=0.05)


def test_pictures():
    mesh = sea()
    x, depth = np.array([500.0, 700.0, 900.0]), np.array([-10.0, 100.0, 250.0, 400.0])
    push = sf2.source(600.0, 100.0, **SHOT)
    keys = {"duration": 0.4, "sampling_rate": 5.0}
    needs = sf2.requirements(mesh, push, sf2.grid(x, depth, component="Z"), **keys)
    assert needs["traces"] == 12
    at = [(a, b) for b in depth[1:] for a in x]
    receivers = pd.DataFrame(at, columns=["x", "depth"])
    records = sf2.simulate(mesh, push, receivers, duration=0.4, sampling_rate=100.0)
    for k, component in enumerate("ZX"):
        points = sf2.grid(x, depth, component=component)
        pictures = sf2.simulate(mesh, push, points, **keys)
        assert pictures.dims == ("time", "depth", "distance")
        assert pictures.shape == (needs["samples"], 4, 3)
        np.testing.assert_array_equal(pictures.get_array("distance"), x)
        np.testing.assert_array_equal(pictures.get_array("depth"), depth)
        assert np.isnan(pictures.data[:, 0]).all()  # above the sea
        # from time 0 on every 20th sample of the records
        want = records.data[k::2, records.shape[1] - 41 :: 20]
        got = pictures.data[-3:, 1:].reshape(3, 9).T
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-3 * np.abs(want).max())
    # of pressure those in the water
    pressure = sf2.simulate(mesh, push, sf2.grid(x, depth), quantity="pressure", **keys)
    dry = np.isnan(pressure.data).all(axis=(0, 2))
    np.testing.assert_array_equal(dry, depth != 100.0)
    rock = sf2.simulate(small(), push, sf2.grid(x, depth), quantity="pressure", **keys)
    assert np.isnan(rock.data).all()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"x": []}, "x: must be finite numbers that increase"),
        ({"depth": [1.0, 1.0]}, "depth: must be finite numbers that increase"),
        ({"depth": [1.0, np.nan]}, "depth: must be finite"),
        ({"component": "N"}, "component: must be 'Z', 'X' or 'Y'"),
    ],
)
def test_bad_grids(change, message):
    with pytest.raises(ValueError, match=message):
        sf2.grid(**({"x": [1.0, 2.0], "depth": [1.0, 2.0]} | change))


def test_the_component_must_fit():
    across = sf2.grid([700.0], [100.0], component="Y")
    push = sf2.source(600.0, 100.0, **SHOT)
    with pytest.raises(ValueError, match="component: must be 'Z' or 'X' for the"):
        sf2.requirements(small(), push, across, duration=0.1, sampling_rate=5.0)
    with pytest.raises(ValueError, match="sampling_rate: give the pictures per second"):
        sf2.requirements(small(), push, across, duration=0.1)
    with pytest.raises(ValueError, match="component: must be None for the pressure"):
        keys = {"duration": 0.1, "sampling_rate": 5.0, "quantity": "pressure"}
        sf2.requirements(small(), push, across, **keys)


def test_a_cable_must_not_cross_a_valley():
    valley = line(0.0, 200.0, 0.0)
    mesh = sf2.mesh(sf2.section(ROCK, **KEYS, surface=valley), frequency_max=10.0)
    push = sf2.source(700.0, 400.0, **SHOT)
    keys = {"spacing": 100.0, "gauge_length": 100.0}
    with pytest.raises(
        ValueError, match="the cable: x = 1000, depth = 1 m is not inside"
    ):
        over = sf2.cable([0.0, 2000.0], 1.0, **keys)
        sf2.requirements(mesh, push, over, duration=0.1)
    # also where only 4 m of it are in the air, between two channels
    dent = pd.DataFrame({"x": [0, 80, 100, 120, 200], "depth": [0, 0, 5, 0, 0]})
    rock = velocity.layered_model([0.0], [1800.0], [900.0], density=[2050.0])
    dented = sf2.mesh(
        sf2.section(rock, x_min=0.0, x_max=200.0, depth_max=100.0, surface=dent),
        frequency_max=28.0,
    )
    shot = sf2.source(40.0, 1.0, force=[0.0, 0.0, -1e4])
    level = [
        sf2.cable([2.5, 197.5], d, spacing=10.0, gauge_length=15.0) for d in (4.5, 5.0)
    ]
    with pytest.raises(ValueError, match=r"the cable: x = 100, depth = 4\.5 m is not"):
        sf2.requirements(dented, shot, level[0], duration=0.1)
    sf2.requirements(dented, shot, level[1], duration=0.1)
    # and in what is left over after its last gauge
    end = sf2.cable([5.0, 65.0, 68.0], [0.0, 0.0, 1.0], spacing=10.0, gauge_length=10.0)
    sf2.requirements(dented, shot, end, duration=0.1)
    end = sf2.cable(
        [5.0, 65.0, 68.0], [0.0, 0.0, -1.0], spacing=10.0, gauge_length=10.0
    )
    with pytest.raises(ValueError, match="the cable: x = 6"):
        sf2.requirements(dented, shot, end, duration=0.1)
    along = sf2.cable(mesh.x[0], mesh.depth[0], **keys)
    patch = sf2.simulate(mesh, push, along, duration=0.1)
    assert np.isfinite(patch.data).all()


@pytest.mark.parametrize("per", [1.0, 1.2, 1.5, 2.0, 2.5])
def test_a_wall_between_uneven_layers_keeps_its_corners(per):
    top, base = line(400, 300, 350), line(700, 750, 600)
    ends = np.array([900.0, 1300.0])
    upper, lower = (np.interp(ends, t["x"], t["depth"]) for t in (top, base))
    x = [900.0, 1000.0, 1300.0, 1300.0, 1000.0, 900.0]
    depth = [upper[0], 300.0, upper[1], lower[1], 750.0, lower[0]]
    wall = sf2.body(x, depth, velocity_p=2200.0, velocity_s=1200.0, density=2100.0)
    layers = pd.DataFrame(
        {"depth": [0, 350, 700], "vp": [2500, 1500, 3000], "vs": [1400, 0, 1700]}
    ).assign(density=[2200, 1000, 2700])
    section = sf2.section(layers, **KEYS, interfaces={1: top, 2: base}, bodies=[wall])
    mesh = sf2.mesh(section, frequency_max=20.0, elements_per_wavelength=per)
    rows, columns = np.nonzero(mesh.material == 3)
    left, right = columns.min(), columns.max() + 1
    above, below = rows.min(), rows.max() + 1
    assert (mesh.material[above:below, left:right] == 3).all()
    for got, want in ((above, upper), (below, lower)):
        np.testing.assert_allclose(mesh.x[got, [left, right]], ends, atol=0.1)
        np.testing.assert_allclose(mesh.depth[got, [left, right]], want, atol=0.1)
