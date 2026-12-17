"""`seis.greens.qseis` and its binding ``seis._seis.qseis``: the API,
physical checks, zero copy, validation, fuzzing and thread-count
determinism. The comparisons with the original QSEIS are in
``tests/oracle_tests/test_greens.py``."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import qseis as _qseis
from seis._seis.common import _data_address
from shared import run_with_threads

from seis import greens
from seis.test import assert_runs_on_seis_pool

#: A crust over a mantle, with attenuation.
MODEL = pd.DataFrame(
    {
        "top": [0.0, 2000.0, 10000.0],
        "vp": [4000.0, 6000.0, 7000.0],
        "vs": [2300.0, 3500.0, 4000.0],
        "density": [2500.0, 2800.0, 3000.0],
        "qp": [200.0, 500.0, 800.0],
        "qs": [100.0, 250.0, 400.0],
    }
)
LAYERS = [MODEL[c].to_numpy() for c in ("top", "vp", "vs", "density", "qp", "qs")]
GRID = dict(source_depths=[5000.0], distances=[10000.0, 20000.0])
#: The largest signal of a trace before its P wave, relative to its peak
#: (observed: 2.2 %, ZDD; the wrapped-around late field and the repeated
#: static field of the wavenumber sum).
TOLERANCE_EARLY = 0.03
#: The largest difference from greens.wholespace, relative to the peak.
TOLERANCE_WHOLE_SPACE = 0.06


def arrays(**kw):
    model = dict(zip(("depth", "vp", "vs", "density", "qp", "qs"), LAYERS, strict=True))
    return greens.qseis.compute_arrays(
        **(model | GRID | {"sampling_rate": 10.0, "duration": 12.0} | kw)
    )


# --------------------------------------------------------------------------
# the API
# --------------------------------------------------------------------------


def test_compute_gives_a_store():
    store = greens.qseis.compute(MODEL, **GRID, sampling_rate=10.0, duration=12.0)
    assert isinstance(store, greens.Store)
    [block] = store.blocks()
    assert block.dims == greens.LAYERED_DIMS
    assert block.dtype == np.float32 and not block.values.flags.writeable
    assert block.shape == (1, 1, 2, 15, 121)
    assert list(block.component.values) == list(greens.qseis.COMPONENTS)
    assert block.receiver_depth.values.tolist() == [0.0]
    np.testing.assert_allclose(block.time.values, np.arange(121) * 0.1)
    # Each trace starts the lead before its P arrival: half the wavelet
    # (0.4 s) and two samples.
    lead = json.loads(store.manifest["parameters"])["lead"]
    assert lead == pytest.approx(0.2 + 0.2)
    tp = greens.qseis.p_times(MODEL, **GRID)
    np.testing.assert_allclose(block.t0.values, tp - lead)
    # The static displacement is the last sample.
    np.testing.assert_allclose(
        block.static.values, block.isel(time=-1).values, rtol=1e-6, atol=0
    )
    assert block.attrs["max_frequency"] == pytest.approx(
        greens.qseis.MAX_FREQUENCY_TAU * 10.0 / 4.0
    )
    manifest = store.manifest
    assert manifest["engine"] == "qseis"
    assert manifest["engine_version"] == greens.qseis.core.ENGINE_VERSION
    pd.testing.assert_frame_equal(store.model, MODEL, check_dtype=False)


def test_compute_matches_compute_arrays():
    store = greens.qseis.compute(
        MODEL, **GRID, sampling_rate=10.0, duration=12.0, components=["ZSS", "THF"]
    )
    [block] = store.blocks()
    raw = arrays(components=["ZSS", "THF"], t0=block.t0.values)
    np.testing.assert_array_equal(block.values, raw["data"].astype(np.float32))
    np.testing.assert_array_equal(block.t0.values, raw["t0"])
    assert list(block.component.values) == ["ZSS", "THF"] == raw["components"]
    assert raw["dt"] == 0.1
    assert raw["max_frequency"] == greens.qseis.MAX_FREQUENCY_TAU / 0.4


def test_p_times():
    tp = greens.qseis.p_times(
        MODEL,
        source_depths=[1000.0, 5000.0],
        distances=[100.0, 30000.0],
        receiver_depths=[0.0, 3000.0],
    )
    assert tp.shape == (2, 2, 2)
    # Straight up through the top layer.
    assert tp[0, 0, 0] == pytest.approx(np.hypot(100.0, 1000.0) / 4000.0, rel=1e-6)
    # A receiver below the source takes the reciprocal ray.
    swapped = greens.qseis.p_times(
        MODEL,
        source_depths=[3000.0],
        distances=[100.0, 30000.0],
        receiver_depths=[1000.0],
    )
    np.testing.assert_allclose(tp[0, 1], swapped[0, 0])
    # The flattened model is faster below, so its times are no later.
    flat = greens.qseis.p_times(
        MODEL,
        source_depths=[1000.0, 5000.0],
        distances=[100.0, 30000.0],
        receiver_depths=[0.0, 3000.0],
        flat_earth=True,
    )
    assert np.all(flat <= tp + 1e-9)
    with pytest.raises(ValueError, match="half the Earth's radius"):
        greens.qseis.p_times(
            MODEL, source_depths=[4e6], distances=[1e4], flat_earth=True
        )


def test_a_rate_per_distance_gives_one_block_per_rate():
    distances = [10000.0, 20000.0, 50000.0]
    store = greens.qseis.compute(
        MODEL,
        source_depths=[5000.0],
        distances=distances,
        sampling_rate=lambda d: np.where(d < 30000.0, 10.0, 2.0),
        duration=lambda d: np.where(d < 30000.0, 12.0, 20.0),
        components=["ZEX"],
    )
    blocks = store.blocks()
    assert [b.distance.values.tolist() for b in blocks] == [
        distances[:2],
        distances[2:],
    ]
    assert [b.sizes["time"] for b in blocks] == [121, 41]
    # One lead for the store: half the longest wavelet (4 samples at 2 Hz)
    # and two samples of the lowest rate.
    assert json.loads(store.manifest["parameters"])["lead"] == pytest.approx(1.0 + 1.0)
    tp = greens.qseis.p_times(MODEL, source_depths=[5000.0], distances=distances)
    t0 = np.concatenate([b.t0.values for b in blocks], axis=2)
    np.testing.assert_allclose(t0, tp - 2.0)
    [scalar] = greens.qseis.compute(
        MODEL, source_depths=[5000.0], distances=distances, sampling_rate=lambda d: 5.0
    ).blocks()
    assert scalar.sizes["distance"] == 3


def test_the_lead():
    kw = dict(**GRID, sampling_rate=10.0, duration=12.0, components=["ZEX"])
    store = greens.qseis.compute(MODEL, lead=1.0, **kw)
    assert json.loads(store.manifest["parameters"])["lead"] == 1.0
    assert [b.attrs["lead"] for b in store.blocks()] == [1.0]
    # Stores of one lead join.
    far = greens.qseis.compute(
        MODEL, lead=1.0, **(kw | {"distances": [30000.0, 40000.0]})
    )
    assert len(greens.concat([store, far]).blocks()) == 2
    with pytest.raises(ValueError, match="at least half the longest wavelet"):
        greens.qseis.compute(MODEL, lead=0.1, **kw)
    with pytest.raises(TypeError, match="unexpected keyword"):
        greens.qseis.compute(MODEL, t_start=1.0, **kw)  # type: ignore[call-arg]


def test_max_frequency_sets_the_wavelet_of_every_block():
    kw = dict(source_depths=[5000.0], components=["ZEX"], max_frequency=0.08)
    blocks = greens.qseis.compute(
        MODEL,
        distances=[10000.0, 50000.0],
        sampling_rate=[(0.0, 10.0), (30000.0, 2.0)],
        duration=30.0,
        **kw,
    ).blocks()
    assert [b.attrs["max_frequency"] for b in blocks] == pytest.approx([0.08, 0.08])
    # The same as the wavelet duration in samples that it stands for, with
    # the same lead.
    samples = greens.qseis.MAX_FREQUENCY_TAU * 10.0 / 0.08
    [want] = greens.qseis.compute(
        MODEL,
        distances=[10000.0],
        sampling_rate=10.0,
        duration=30.0,
        source_depths=[5000.0],
        components=["ZEX"],
        wavelet_duration_samples=samples,
        lead=greens.qseis.MAX_FREQUENCY_TAU / 0.08 / 2 + 2 / 2.0,
    ).blocks()
    xr.testing.assert_identical(blocks[0], want)
    with pytest.raises(ValueError, match="not both"):
        arrays(max_frequency=0.08, wavelet_duration_samples=4.0)
    with pytest.raises(ValueError, match=r"at most 0\.442"):
        arrays(max_frequency=1.0)
    with pytest.raises(ValueError, match="at least 4"):
        arrays(wavelet_duration_samples=3.0)


def test_models_from_a_dataset_a_csv_file_and_a_depth_column(tmp_path):
    kw = dict(**GRID, sampling_rate=5.0, duration=8.0)
    want = greens.qseis.compute(MODEL, **kw)
    ds = xr.Dataset(
        {
            c: ("depth", MODEL[c].to_numpy())
            for c in ("vp", "vs", "density", "qp", "qs")
        },
        coords={"depth": MODEL["top"].to_numpy()},
    )
    path = tmp_path / "model.csv"
    MODEL.rename(columns={"top": "depth"}).to_csv(path, index=False)
    for model in (ds, path, str(path)):
        got = greens.qseis.compute(model, **kw)
        assert got.store_id == want.store_id
        xr.testing.assert_identical(got.blocks()[0], want.blocks()[0])


def test_the_default_duration_covers_the_slowest_wave():
    out = arrays(components=["ZSS"], t_reduce=8000.0, duration=None, sampling_rate=5.0)
    # 1.25 * hypot(20 km, 5 km) / 2300 m/s, less the start at 20 km / 8 km/s.
    want = 1.25 * np.hypot(20000.0, 5000.0) / 2300.0 - 2.5
    assert out["data"].shape[-1] == round(want * 5.0) + 1
    np.testing.assert_allclose(out["t0"].ravel(), [1.25, 2.5])
    [block] = greens.qseis.compute(MODEL, **GRID, sampling_rate=5.0).blocks()
    end = block.t0.values + block.time.values[-1]
    assert end.max() == pytest.approx(
        1.25 * np.hypot(20000.0, 5000.0) / 2300.0, abs=0.2
    )


def test_a_fluid_layer_on_top():
    ocean = MODEL.copy()
    ocean.loc[0, ["vs", "qs"]] = [0.0, 0.0]
    [block] = greens.qseis.compute(
        ocean,
        source_depths=[5000.0],
        distances=[10000.0],
        receiver_depths=[2000.0],
        sampling_rate=5.0,
        duration=8.0,
    ).blocks()
    assert np.isfinite(block.values).all() and np.abs(block.values).max() > 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(velocity_model=MODEL.drop(columns="density")), "lacks density"),
        (dict(velocity_model=MODEL.drop(columns=["qp", "qs"])), "lacks qp, qs"),
        (dict(sampling_rate=None), "sampling_rate is required"),
        (dict(sampling_rate=-1.0), "sampling_rate must be positive"),
        (dict(sampling_rate=[1.0]), "from_distance, value"),
        (dict(receiver_depths=[500.0], filter_surface_effects=2), "every receiver"),
        (dict(distances=[2.1e7], flat_earth=True), "half the Earth's circumference"),
        (dict(duration=1e308), "more than the limit"),
        (dict(duration=0.0), "duration must be positive"),
        (dict(distances=[20000.0, 10000.0]), "distances must increase"),
        (dict(max_frequency=1e-5), "longer than the window"),
        (dict(distances=[]), "non-empty"),
        (dict(source_depths=[np.nan]), "source_depths must be finite"),
        (dict(distances=[0.0, 1000.0]), "distances must be finite and > 0"),
        (dict(components=["ZZZ"]), "unknown component"),
        (dict(components=["ZSS", "ZSS"]), "given twice"),
        (dict(slowness_window=(1.0, 0.0, 0.0, 0.0)), "slowness_window"),
        (dict(wavelet_duration_samples=1.0), "wavelet_duration_samples"),
        (dict(duration=0.01), "longer than the window"),
    ],
)
def test_bad_inputs_raise_value_error(change, message):
    kw = dict(velocity_model=MODEL, **GRID, sampling_rate=5.0, duration=8.0) | change
    with pytest.raises(ValueError, match=message):
        greens.qseis.compute(**kw)


def test_compute_arrays_checks_its_sampling_and_model():
    with pytest.raises(ValueError, match="t0 must have shape"):
        arrays(t0=[0.0])
    with pytest.raises(ValueError, match="after the P wave"):
        arrays(t0=np.full((1, 1, 2), 5.0))
    with pytest.raises(ValueError, match="sampling_rate must be positive"):
        arrays(sampling_rate=0.0)
    with pytest.raises(ValueError, match="duration must be positive"):
        arrays(duration=np.inf)
    with pytest.raises(ValueError, match="vp and vs must be positive"):
        arrays(vp=[-1.0, 6000.0, 7000.0], vs=[-1.0, 3500.0, 4000.0], duration=None)


def test_bad_model_kinds():
    with pytest.raises(TypeError, match=r"DataFrame or xarray\.Dataset"):
        greens.qseis.compute([1.0], **GRID, sampling_rate=5.0)
    ds = xr.Dataset({"vp": ("z", [1.0])})
    with pytest.raises(ValueError, match="dim depth"):
        greens.qseis.compute(ds, **GRID, sampling_rate=5.0)
    with pytest.raises(TypeError, match="unexpected keyword"):
        greens.qseis.compute(MODEL, **GRID, sampling_rate=5.0, supp_factor=0.1)


def test_defaults_are_read_only_and_checked_by_the_binding():
    assert greens.qseis.DEFAULTS["wavelet_duration_samples"] == 4.0
    with pytest.raises(TypeError):
        greens.qseis.DEFAULTS["sw_algorithm"] = 2  # type: ignore[index]
    with pytest.raises(TypeError, match="unexpected keyword"):
        _qseis.check_params(sampling=1.0)
    with pytest.raises(ValueError, match="sw_algorithm"):
        _qseis.check_params(sw_algorithm=5)
    with pytest.raises(TypeError):
        greens.qseis.LIMITS["max_samples"] = 1  # type: ignore[index]
    assert set(greens.qseis.LIMITS) == {
        "max_samples",
        "max_bessel_values",
        "max_spectrum_values",
        "max_wavenumber_scan",
        "max_sublayers",
        "max_output_values",
    }


# --------------------------------------------------------------------------
# physics
# --------------------------------------------------------------------------


def test_reciprocity_of_the_forces():
    # G_ij(x, y) = G_ji(y, x): the radial displacement at a receiver of an
    # upward force at the source equals the upward displacement at the
    # source of a force at the receiver pointing away from the source,
    # which is minus the radial force of the swapped geometry. Within 1 %
    # of the peak: the two runs differ in their layers (cut at different
    # depths) and so in their wavenumber limits.
    a = arrays(source_depths=[5000.0], receiver_depths=[1000.0], components=["RVF"])
    b = arrays(source_depths=[1000.0], receiver_depths=[5000.0], components=["ZHF"])
    peak = np.abs(a["data"]).max()
    np.testing.assert_allclose(a["data"], -b["data"], rtol=0, atol=1e-2 * peak)


def test_no_signal_before_the_p_wave():
    out = arrays(components=list(greens.qseis.COMPONENTS))
    t = np.arange(out["data"].shape[-1]) * out["dt"]
    # P reaches 10 km after more than 10 km / 7 km/s; the wavelet is 0.4 s.
    # Each trace below TOLERANCE_EARLY of its own peak.
    traces = out["data"][0, 0, 0]
    early = traces[:, t < 10000.0 / 7000.0 - 0.3]
    ratio = np.abs(early).max(axis=1) / np.abs(traces).max(axis=1)
    assert ratio.max() < TOLERANCE_EARLY, dict(
        zip(greens.qseis.COMPONENTS, ratio, strict=True)
    )


def test_zero_phase_shift_follows_t_start():
    a = arrays(components=["ZEX"], t_start=0.0)
    b = arrays(components=["ZEX"], t_start=0.5)
    # Within 1 % of the peak: the windows differ, and so do the waves
    # wrapped around into them.
    np.testing.assert_allclose(
        b["data"][..., :-5],
        a["data"][..., 5:],
        rtol=0,
        atol=1e-2 * np.abs(a["data"]).max(),
    )
    np.testing.assert_array_equal(b["t0"], 0.5)


def test_a_homogeneous_model_without_surface_is_the_whole_space():
    # QSEIS with the free surface filtered out against greens.wholespace,
    # aligned on time after the origin and both convolved with a 1 s
    # triangle (their anti-alias filters differ). Within
    # TOLERANCE_WHOLE_SPACE of each trace's peak: QSEIS's wavenumber
    # integration leaves the near and static field low by up to about 10 %
    # here (observed at most 5.1 % of the peak, REX).
    vp, vs, density = 6000.0, 3464.0, 2700.0
    model = pd.DataFrame(
        {"top": [0.0], "vp": [vp], "vs": [vs], "density": [density]}
        | {"qp": [np.inf], "qs": [np.inf]}
    )
    grid = dict(
        source_depths=[10000.0],
        distances=[4000.0, 8000.0, 12000.0],
        receiver_depths=[0.0, 3000.0],
        sampling_rate=20.0,
        duration=9.0,
    )
    [q] = greens.qseis.compute(model, filter_surface_effects=1, **grid).blocks()
    [w] = greens.wholespace.compute(vp=vp, vs=vs, density=density, **grid).blocks()
    dt = 0.05
    triangle = np.convolve(np.ones(20), np.ones(20)) / 400.0
    for c in greens.qseis.COMPONENTS:
        for j, k in np.ndindex(2, 3):
            a, b = (x.sel(component=c).values[0, j, k].astype(float) for x in (q, w))
            ta = q.t0.values[0, j, k] + dt * np.arange(a.size)
            tb = w.t0.values[0, j, k] + dt * np.arange(b.size)
            t = tb[(tb >= ta[0] - 1e-9) & (tb <= ta[-1] + 1e-9)]
            sa, sb = (
                np.convolve(np.interp(t, tx, x), triangle)[: t.size]
                for tx, x in ((ta, a), (tb, b))
            )
            err = np.abs(sa - sb).max() / np.abs(sb).max()
            assert err < TOLERANCE_WHOLE_SPACE, (c, j, k, err)


def test_gradient_nodes_equal_layers_without_gradients():
    nodes = arrays(
        depth=[0.0, 2000.0, 2000.0, 10000.0, 10000.0],
        vp=[4000.0, 4000.0, 6000.0, 6000.0, 7000.0],
        vs=[2300.0, 2300.0, 3500.0, 3500.0, 4000.0],
        density=[2500.0, 2500.0, 2800.0, 2800.0, 3000.0],
        qp=[200.0, 200.0, 500.0, 500.0, 800.0],
        qs=[100.0, 100.0, 250.0, 250.0, 400.0],
        gradients=True,
    )
    np.testing.assert_array_equal(nodes["data"], arrays()["data"])


# --------------------------------------------------------------------------
# the binding: zero copy, fuzzing, threads
# --------------------------------------------------------------------------


def _binding(model=LAYERS, sd=(5000.0,), rd=(0.0,), d=(10000.0,), comps=("ZSS",), **kw):
    return _qseis.compute(
        [np.ascontiguousarray(m, dtype=np.float64) for m in model],
        np.asarray(sd, dtype=np.float64),
        np.asarray(rd, dtype=np.float64),
        np.asarray(d, dtype=np.float64),
        list(comps),
        kw.pop("dt", 0.1),
        kw.pop("n", 64),
        **kw,
    )


def test_inputs_are_not_copied_and_outputs_are_moved():
    model = [np.ascontiguousarray(m) for m in LAYERS]
    sd, rd, d = np.array([5000.0]), np.array([0.0]), np.array([10000.0, 20000.0])
    out = _qseis.compute(
        model, sd, rd, d, ["ZSS"], 0.1, 64, _debug_input_addresses=True
    )
    names = ("depth", "vp", "vs", "density", "qp", "qs")
    want = {n: _data_address(m) for n, m in zip(names, model, strict=True)}
    want |= {"source_depths": _data_address(sd), "receiver_depths": _data_address(rd)}
    want |= {"distances": _data_address(d)}
    assert out["_input_addresses"] == want
    for key in ("data", "t0", "static"):
        assert out[key].flags.owndata is False and out[key].base is not None, key


def test_binding_checks_its_arguments():
    with pytest.raises(ValueError, match="model must be 6 arrays"):
        _binding(model=LAYERS[:5])
    with pytest.raises(ValueError, match="dtype float64"):
        _qseis.compute(
            [m.astype(np.float32) for m in LAYERS], *[np.ones(1)] * 3, ["ZSS"], 0.1, 4
        )
    with pytest.raises(ValueError, match="n must not be negative"):
        _binding(n=-1)
    with pytest.raises(ValueError, match="at least 2 samples"):
        _binding(n=1)
    with pytest.raises(ValueError, match="strictly increasing"):
        _binding(model=[np.array([0.0, 0.0]), *[np.ones(2)] * 5])
    with pytest.raises(ValueError, match="not decrease"):
        _binding(model=[np.array([1.0, 0.0]), *[np.ones(2)] * 5], layers=False)
    with pytest.raises(ValueError, match="more than the limit"):
        _binding(n=_qseis.LIMITS["max_samples"] + 1)
    # Strided inputs are read (copied) correctly.
    strided = np.array([3000.0, -1.0, 5000.0, -1.0])[::2]
    assert not strided.flags.c_contiguous
    got = _binding(sd=strided)["data"]
    np.testing.assert_array_equal(got, _binding(sd=strided.copy())["data"])
    assert got.shape == (2, 1, 1, 1, 64)
    with pytest.raises(ValueError, match="shape"):
        _binding(t0=np.zeros((1, 1, 2)))


finite = st.floats(-1e7, 1e7, allow_nan=False)
anything = st.one_of(finite, st.just(np.nan), st.just(np.inf), st.just(-np.inf))


@st.composite
def calls(draw):
    n_layers = draw(st.integers(0, 3))
    model = [
        np.sort(
            np.array(draw(st.lists(anything, min_size=n_layers, max_size=n_layers)))
        )
    ]
    for _ in range(5):
        model.append(
            np.array(draw(st.lists(anything, min_size=n_layers, max_size=n_layers)))
        )
    pos = st.lists(st.one_of(anything, st.floats(0.0, 3e4)), min_size=0, max_size=3)
    return dict(
        model=model,
        sd=draw(pos),
        rd=draw(pos),
        d=draw(pos),
        comps=draw(
            st.lists(st.sampled_from([*greens.qseis.COMPONENTS, "X"]), max_size=3)
        ),
        dt=draw(st.one_of(st.floats(0.01, 1.0), anything)),
        n=draw(st.integers(-2, 40)),
        layers=draw(st.booleans()),
        sw_algorithm=draw(st.integers(0, 5)),
        wavelet_duration_samples=draw(st.floats(0.0, 8.0)),
        filter_surface_effects=draw(st.integers(0, 3)),
    )


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(calls())
def test_fuzz_binding_raises_value_error_or_succeeds(call):
    try:
        out = _binding(**call)
    except ValueError:
        return
    assert np.isfinite(out["data"]).all()
    assert out["data"].shape[-1] == call["n"]


SCRIPT = """
import pickle, sys
import pandas as pd
from seis import greens
model = pd.DataFrame({
    "top": [0.0, 2000.0], "vp": [4000.0, 6000.0], "vs": [2300.0, 3500.0],
    "density": [2500.0, 2800.0], "qp": [200.0, 500.0], "qs": [100.0, 250.0],
})
out = [greens.qseis.compute_arrays(
    **{c if c != "top" else "depth": model[c].to_numpy() for c in model.columns},
    source_depths=[3000.0, 6000.0], receiver_depths=[0.0, 500.0],
    distances=[5000.0, 15000.0], sampling_rate=10.0, duration=8.0, **kw,
)["data"] for kw in ({}, {"sw_algorithm": 2, "filter_surface_effects": 1})]
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    run_with_threads(SCRIPT, threads=("1", "4", None))


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import pandas as pd\n"
        "from seis import greens\n"
        "m = pd.DataFrame({'top': [0.0], 'vp': [6000.0], 'vs': [3500.0],\n"
        "    'density': [2700.0], 'qp': [500.0], 'qs': [250.0]})\n"
        "greens.qseis.compute(m, source_depths=[5000.0], distances=[1e4],\n"
        "    sampling_rate=10.0, duration=6.0)\n",
        threads=3,
    )
