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
        (
            {"velocity_model": MODEL.assign(qp=[np.inf, 80.0], qs=np.inf)},
            "qp is not used",
        ),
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
    assert needs["memory"] > m.check()["memory"] + 8 * more
    with caplog.at_level(logging.INFO, logger="seis.simulate"):
        patch = sf2.simulate(m, source, RECEIVERS, duration=0.5)
    assert patch.shape == (4, needs["samples"])
    assert "160 elements" in caplog.text
    for name in ("memory", "element_steps"):
        limit = {f"max_{name}": needs[name] - 1}
        with pytest.raises(ValueError, match=f"max_{name}: must be at least"):
            sf2.simulate(m, source, RECEIVERS, duration=0.5, **limit)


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
thin = sf2.mesh(sf2.section(MODEL, x=(0, 2000), bottom=250.0), max_frequency=30.0)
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
        assert 30e6 < said < 10 * was and was < 1.05 * said + 5e6, out


def test_a_flat_mesh_takes_a_block_in_each_strip():
    """Of 8 elements, however few are used."""
    model = velocity.layered_model([0.0], [1800.0], [900.0], density=[2000.0])
    flat = sf2.mesh(sf2.section(model, x=(0.0, 3840.0), bottom=60.0), max_frequency=10)
    assert flat.material.shape == (1, 64)
    assert flat.check()["memory"] > 64 * 8 * 25 * 6 * 8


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
    keys = {"duration": 0.1, "max_memory": 100e6}
    for owner, name in (
        (sf2.Cable, "_terms"), (sf2.Cable, "_gauges"), (core, "_series"),
        (core, "_check_samples"), (core, "_stations"),
    ):  # fmt: skip
        monkeypatch.setattr(owner, name, never)
    with pytest.raises(ValueError, match="max_memory: must be at least"):
        sf2.simulate(small(), shot, fibre, **keys)
    # and beyond the hard limits also by requirements(), whatever max_memory is
    many = pd.DataFrame({"x": np.linspace(0, 1200, 500), "depth": 0.0})
    for given, message in (
        ({"receivers": many, "duration": 21000.0}, "2000000000 values in the output"),
        ({"sources": [shot] * 60, "duration": 40000.0}, "steps of all sources"),
    ):
        run = {"sources": shot, "receivers": RECEIVERS, "sampling_rate": 100.0}
        with pytest.raises(ValueError, match=message):
            sf2.requirements(small(), **(run | given))
    fine = sf2.cable([0, 1200], 0.0, spacing=1e-9, gauge_length=10.0)
    with pytest.raises(ValueError, match="receivers: must make at most 100000000 "):
        sf2.requirements(small(), shot, fine, duration=0.1)


@pytest.mark.parametrize("gauge", [0.3, 1.0, 7.0, 50.0])
def test_the_pieces_of_a_cable_are_counted_before_they_are_made(gauge):
    at = np.sort(np.random.default_rng(3).uniform(0, 100, 400))
    fibre = sf2.cable(at, np.sin(at), spacing=1.0, gauge_length=gauge)
    assert len(fibre._terms()[0]) == 2 * fibre._count()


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
    with pytest.raises(TypeError, match="must be a name or samples, got a function"):
        sf2.source(0, 0, **SHOT, source_time_function=np.sin)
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
                ValueError, match=r"sources\[0\].source_time_function: the spec"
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
    with pytest.raises(ValueError, match=r"below 0\.1 of its peak, got 0\.25"):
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
        ValueError, match=r"sampling_rate: must be at least 10 .* \(100 Hz"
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


@pytest.mark.parametrize("rate", [100.0, 300.0, 1024.0, 77.123, 1000 / 7])
@pytest.mark.parametrize("time", ["1970-01-01", "2024-05-06T07:08:09.123456789"])
def test_a_sample_is_at_time_zero(rate, time):
    source = sf2.source(600.0, 100.0, **SHOT)
    patch = sf2.simulate(
        small(), source, RECEIVERS, duration=0.3, sampling_rate=rate, time=time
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


@pytest.mark.parametrize("x", [0.0, 5e5, 4.2e6])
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
        "absorbing": [True, True, True, False],
    }  # fmt: skip
    return [*m._arrays(), sources, series, terms, np.array([0, 1, 2])], keys


def test_the_time_functions_are_not_copied():
    args, keys = _arguments()
    out = binding.simulate(*args, **keys, _debug_input_addresses=True)
    series = args[7]
    assert out["_input_addresses"]["series"] == series.__array_interface__["data"][0]


@pytest.mark.parametrize(
    ("where", "value", "message"),
    [
        (0, np.zeros((2, 2)), "x: must have shape"),
        (2, np.zeros((8, 20)), "material: must have dtype int64"),
        (3, np.ones(1), "vp, vs and density: must have the same length"),
        (6, np.zeros((1, 9)), "sources: must have 10 columns"),
        (7, np.zeros((2, 60)), "series: must be contiguous with a row"),
        (7, np.full((1, 60), np.nan), "source time functions"),
        (8, np.zeros((2, 4)), "terms: must have 5 columns"),
        (9, np.array([0, 1, 5]), "offsets"),
        ("quantity", "strain", "quantity: unknown"),
        ("every", 0, "every: must be positive"),
        ("dt", 1.0, "dt: must be at most"),
        ("dt", 0.51 * small().check()["crossing_time"], "dt: must be at most"),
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
                "PYTHONPATH": _PATH,
            },
            capture_output=True, text=True, check=True,
        ).stdout
        for n in ("1", "2", "5")
    }  # fmt: skip
    assert len(digests) == 1
    assert len(digests.pop().split()) == 3
