"""`seis.greens.qseis` and its binding ``seis._seis.qseis``: the API,
physical checks, zero copy, validation, fuzzing and thread-count
determinism. The comparisons with the original QSEIS are in
``tests/oracle_tests/test_greens.py``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from greens_helpers import hspec96_arrays, qseis_arrays
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.signal import butter, sosfiltfilt
from seis._seis import qseis as _qseis
from seis._seis.common import _data_address
from shared import layers_dataset, run_with_threads

from seis import greens
from seis.core.velocity import layered_model
from seis.greens._engine import LEAD_PERIODS, MAX_FREQUENCY_FRACTION
from seis.greens._store import LAYERED_DIMS, MODEL_COLUMNS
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
COMPONENTS = list(_qseis.COMPONENTS)
HERE = Path(__file__).parent
LAYERS = [MODEL[c].to_numpy() for c in ("top", "vp", "vs", "density", "qp", "qs")]
GRID = dict(source_depths=[5000.0], distances=[10000.0, 20000.0])
#: The largest signal of a trace before its P wave, relative to its peak
#: (observed: 2.2 %, ZDD; the wrapped-around late field and the repeated
#: static field of the wavenumber sum).
TOLERANCE_EARLY = 0.03
#: The largest difference from greens.wholespace, relative to the peak.
TOLERANCE_WHOLE_SPACE = 0.04


def arrays(model=LAYERS, **kw):
    kw = GRID | {"sampling_rate": 10.0, "duration": 12.0} | kw
    return qseis_arrays(model, **kw)


# --------------------------------------------------------------------------
# the API
# --------------------------------------------------------------------------


def test_compute_gives_a_store():
    store = greens.qseis.compute(MODEL, **GRID, sampling_rate=10.0, duration=10.4)
    assert isinstance(store, greens.Store)
    [block] = store
    assert block.dims == LAYERED_DIMS
    assert block.dtype == np.float32 and not block.data.flags.writeable
    assert block.shape == (1, 1, 2, 15, 121)
    assert block.get_array("component").to_pylist() == COMPONENTS
    assert block.get_array("receiver_depth").tolist() == [0.0]
    np.testing.assert_allclose(block.get_array("time"), np.arange(121) * 0.1)
    # Each trace starts the lead before its P arrival: four periods of the
    # default max_frequency, a quarter of the sampling rate.
    lead = json.loads(store.manifest["parameters"])["lead"]
    assert lead == pytest.approx(LEAD_PERIODS / 2.5)
    tp = p_times(**GRID)
    np.testing.assert_allclose(block.get_array("t0"), tp - lead)
    # The static displacement is the last sample.
    np.testing.assert_allclose(
        block.get_array("static"), block.data[..., -1], rtol=1e-6, atol=0
    )
    assert block.attrs["max_frequency"] == MAX_FREQUENCY_FRACTION * 10.0
    manifest = store.manifest
    assert manifest["engine"] == "qseis"
    assert "QSEIS 2006a" in manifest["engine_version"]
    pd.testing.assert_frame_equal(store.model, MODEL, check_dtype=False)


def test_compute_matches_the_binding():
    store = greens.qseis.compute(
        MODEL, **GRID, sampling_rate=10.0, duration=10.4, components=["ZSS", "THF"]
    )
    [block] = store
    raw = arrays(components=["ZSS", "THF"], t0=block.get_array("t0"))
    np.testing.assert_array_equal(block.data, raw["data"].astype(np.float32))
    np.testing.assert_array_equal(block.get_array("t0"), raw["t0"])
    assert block.get_array("component").to_pylist() == ["ZSS", "THF"]
    assert raw["dt"] == 0.1
    assert raw["max_frequency"] == 2.5


def p_times(model=MODEL, *, source_depths, distances, receiver_depths=(0.0,), **kw):
    layers = [model[c].to_numpy() for c in MODEL_COLUMNS]
    grid = (np.asarray(v) for v in (source_depths, receiver_depths, distances))
    return _qseis.first_p_times(layers, *grid, **kw)


def test_p_times():
    grid = dict(
        source_depths=[1000.0, 5000.0],
        distances=[100.0, 30000.0],
        receiver_depths=[0.0, 3000.0],
    )
    tp = p_times(**grid)
    assert tp.shape == (2, 2, 2)
    # Straight up through the top layer.
    assert tp[0, 0, 0] == pytest.approx(np.hypot(100.0, 1000.0) / 4000.0, rel=1e-6)
    # A receiver below the source takes the reciprocal ray.
    swapped = p_times(
        source_depths=[3000.0], distances=[100.0, 30000.0], receiver_depths=[1000.0]
    )
    np.testing.assert_allclose(tp[0, 1], swapped[0, 0])
    # The flattened model is faster below, so its times are no later.
    flat = p_times(**grid, sw_flat_earth_transform=True)
    assert np.all(flat <= tp + 1e-9)
    with pytest.raises(ValueError, match="half the Earth's radius"):
        p_times(source_depths=[4e6], distances=[1e4], sw_flat_earth_transform=True)
    # Flattening makes gradients of the layers: at a sampling rate they
    # are cut as a run at it cuts them, within 1 % of the default cut.
    cut = dict(vp_res=0.05, vs_res=0.05, ro_res=0.05)
    sampled = p_times(**grid, dt=0.1, sw_flat_earth_transform=True, **cut)
    np.testing.assert_allclose(sampled, flat, rtol=0.01)
    with pytest.raises(ValueError, match="first P times"):
        many = np.arange(1000.0)
        p_times(source_depths=many, distances=many + 1, receiver_depths=many)
    # QSEIS's nodes: the same layers, the same times.
    nodes = pd.DataFrame(
        {c: np.repeat(MODEL[c].to_numpy(), 2)[:-1] for c in MODEL.columns}
    )
    nodes["top"] = [0.0, 2000.0, 2000.0, 10000.0, 10000.0]
    np.testing.assert_allclose(p_times(nodes, **grid, layers=False), tp)


def test_p_times_take_the_head_wave_under_a_fast_lid():
    lid = pd.DataFrame(
        {
            "top": [0.0, 2000.0],
            "vp": [7500.0, 5000.0],
            "vs": [4300.0, 2900.0],
            "density": [3000.0, 2700.0],
            "qp": [500.0, 500.0],
            "qs": [250.0, 250.0],
        }
    )
    [[[tp]]] = p_times(
        lid, source_depths=[6000.0], receiver_depths=[6000.0], distances=[40000.0]
    )
    # Up 4 km to the lid at 5 km/s, along it at 7.5 km/s and down again:
    # more than a second before the direct wave at 8 s.
    c = np.sqrt(1 / 5000.0**2 - 1 / 7500.0**2)
    assert tp == pytest.approx(40000.0 / 7500.0 + 2 * 4000.0 * c, rel=1e-12)
    assert tp < 40000.0 / 5000.0 - 1.0
    # compute() starts the traces from it.
    store = greens.qseis.compute(
        lid,
        source_depths=[6000.0],
        receiver_depths=[6000.0],
        distances=[40000.0],
        sampling_rate=5.0,
        duration=20.0,
        components=["ZEX"],
    )
    [block] = store
    assert block.get_array("t0").item() == pytest.approx(tp - block.attrs["lead"])


def test_a_rate_per_distance_gives_one_block_per_rate():
    distances = [10000.0, 20000.0, 50000.0]
    store = greens.qseis.compute(
        MODEL,
        source_depths=[5000.0],
        distances=distances,
        sampling_rate=lambda d: np.where(d < 30000.0, 10.0, 2.0),
        duration=lambda d: np.where(d < 30000.0, 4.0, 12.0),
        components=["ZEX"],
    )
    blocks = list(store)
    assert [b.get_array("distance").tolist() for b in blocks] == [
        distances[:2],
        distances[2:],
    ]
    assert [b.shape[-1] for b in blocks] == [121, 41]
    # One lead for the store: four periods of the lowest max_frequency
    # (0.5 Hz at 2 Hz); each block keeps its own band.
    assert json.loads(store.manifest["parameters"])["lead"] == pytest.approx(8.0)
    assert [b.attrs["max_frequency"] for b in blocks] == [2.5, 0.5]
    tp = p_times(source_depths=[5000.0], distances=distances)
    t0 = np.concatenate([b.get_array("t0") for b in blocks], axis=2)
    np.testing.assert_allclose(t0, tp - 8.0)
    [scalar] = greens.qseis.compute(
        MODEL, source_depths=[5000.0], distances=distances, sampling_rate=lambda d: 5.0
    )
    assert scalar.shape[2] == 3


def test_the_lead():
    kw = dict(**GRID, sampling_rate=10.0, duration=12.0, components=["ZEX"])
    store = greens.qseis.compute(MODEL, lead=1.0, **kw)
    assert json.loads(store.manifest["parameters"])["lead"] == 1.0
    assert [b.attrs["lead"] for b in store] == [1.0]
    # Stores of one lead join.
    far = greens.qseis.compute(
        MODEL, lead=1.0, **(kw | {"distances": [30000.0, 40000.0]})
    )
    assert len(greens.concat([store, far])) == 2
    # At least a period of max_frequency (2.5 Hz).
    with pytest.raises(ValueError, match=r"at least 1 / max_frequency, 0\.4 s"):
        greens.qseis.compute(MODEL, lead=0.3, **kw)
    assert greens.qseis.compute(MODEL, lead=0.4, **kw)[0].attrs["lead"] == 0.4


def test_max_frequency_is_the_same_for_every_block():
    kw = dict(source_depths=[5000.0], components=["ZEX"], max_frequency=0.4)
    blocks = greens.qseis.compute(
        MODEL,
        distances=[10000.0, 50000.0],
        sampling_rate=[(0.0, 10.0), (30000.0, 2.0)],
        duration=20.0,
        **kw,
    )
    assert [b.attrs["max_frequency"] for b in blocks] == [0.4, 0.4]
    assert [b.attrs["lead"] for b in blocks] == [10.0, 10.0]
    # The arrays of the first block, from the same starts.
    raw = arrays(
        distances=[10000.0],
        duration=30.0,
        t0=blocks[0].get_array("t0"),
        **kw,
    )
    np.testing.assert_array_equal(blocks[0].data, raw["data"].astype(np.float32))
    assert raw["max_frequency"] == 0.4
    with pytest.raises(ValueError, match=r"at most half the Nyquist frequency \(2\.5"):
        arrays(max_frequency=2.6)
    with pytest.raises(ValueError, match="at least one frequency step"):
        arrays(max_frequency=1e-4)
    # A numpy scalar is recorded as a float, so the manifest is JSON.
    store = greens.qseis.compute(
        MODEL, **GRID, sampling_rate=10.0, duration=12.0, max_frequency=np.float32(1.0)
    )
    assert json.loads(store.manifest["parameters"])["max_frequency"] == 1.0


def test_legacy_qseis_takes_qseis_wavelet():
    # max_frequency follows from the wavelet: 2 % attenuation.
    store = greens.qseis.legacy.compute(
        MODEL,
        **GRID,
        sampling_rate=10.0,
        duration=12.0,
        components=["ZEX"],
        settings={"wavelet_duration": 8.0},
    )
    [block] = store
    fmax = _qseis.MAX_FREQUENCY_TAU * 10.0 / 8.0
    assert block.attrs["max_frequency"] == pytest.approx(fmax)
    # The lead: the wavelet's duration, at least half of it.
    assert block.attrs["lead"] == pytest.approx(0.8)
    with pytest.raises(ValueError, match=r"at least half the longest wavelet, 0\.4 s"):
        greens.qseis.legacy.compute(
            MODEL,
            **GRID,
            sampling_rate=10.0,
            settings={"wavelet_duration": 8.0},
            lead=0.3,
        )
    # Its default wavelet is 4 samples.
    [default] = greens.qseis.legacy.compute(
        MODEL, **GRID, sampling_rate=10.0, duration=12.0
    )
    assert default.attrs["max_frequency"] == pytest.approx(
        _qseis.MAX_FREQUENCY_TAU * 10.0 / 4.0
    )
    kw = dict(**GRID, sampling_rate=10.0, duration=12.0)
    with pytest.raises(ValueError, match="no 'wavelet_duration'; there are slw, "):
        greens.qseis.compute(MODEL, **kw, settings={"wavelet_duration": 4.0})
    with pytest.raises(ValueError, match="does not apply to legacy runs"):
        greens.qseis.legacy.compute(MODEL, **kw, max_frequency=1.0)
    with pytest.raises(ValueError, match="at least 1"):
        greens.qseis.legacy.compute(MODEL, **kw, settings={"wavelet_duration": 0.5})


def test_models_from_layered_model_a_csv_file_and_a_depth_column(tmp_path):
    kw = dict(**GRID, sampling_rate=5.0, duration=8.0)
    want = greens.qseis.compute(MODEL, **kw)
    by_depth = MODEL.rename(columns={"top": "depth"})
    layered = layered_model(**by_depth)
    path = tmp_path / "model.csv"
    by_depth.to_csv(path, index=False)
    for model in (layered, path, str(path)):
        got = greens.qseis.compute(model, **kw)
        assert got.store_id == want.store_id
        assert got[0] == want[0]


def test_the_default_duration_covers_the_slowest_wave():
    [block] = greens.qseis.compute(MODEL, **GRID, sampling_rate=5.0)
    after = block.get_array("time")[-1] - block.attrs["lead"]  # (the first P)
    assert after == pytest.approx(1.25 * np.hypot(20000.0, 5000.0) / 2300.0, abs=0.2)


def test_no_default_duration_without_velocities():
    for engine in (greens.hspec96, greens.qseis):
        with pytest.raises(ValueError, match="vp and vs must be positive"):
            engine.compute(MODEL.assign(vp=0.0, vs=0.0), **GRID, sampling_rate=5.0)


def test_the_default_duration_reaches_the_first_arrival():
    # 100 m from a source 100 m deep, 1.25 times the S time is 0.051 s,
    # 0.027 s after P: with the lead of 3.2 s that makes 16.1 samples,
    # which rounded would end the window at P.
    model = pd.DataFrame(
        {
            "top": [0.0],
            "vp": [6000.0],
            "vs": [3464.0],
            "density": [2700.0],
            "qp": [np.inf],
            "qs": [np.inf],
        }
    )
    [block] = greens.qseis.compute(
        model,
        source_depths=[100.0],
        distances=[100.0],
        sampling_rate=5.0,
        components=["ZEX"],
    )
    assert block.shape[-1] == 18


def test_a_fluid_layer_on_top():
    ocean = MODEL.copy()
    ocean.loc[0, ["vs", "qs"]] = [0.0, 0.0]
    [block] = greens.qseis.compute(
        ocean,
        source_depths=[5000.0],
        distances=[10000.0],
        receiver_depths=[2000.0],
        sampling_rate=5.0,
        duration=4.8,
    )
    assert np.isfinite(block.data).all() and np.abs(block.data).max() > 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(velocity_model=MODEL.drop(columns="density")), "has no density"),
        (dict(velocity_model=MODEL.drop(columns=["qp", "qs"])), "has no qp, qs"),
        (
            dict(velocity_model=MODEL.assign(depth=0.0, top=0.0)),
            "depth or top, not both",
        ),
        (dict(sampling_rate=-1.0), "sampling_rate: must be finite and positive"),
        (dict(sampling_rate=[1.0]), "from_distance, value"),
        (dict(receiver_depths=[500.0], settings={"isurf": 2}), "every receiver"),
        (
            dict(distances=[2.1e7], settings={"sw_flat_earth_transform": True}),
            "half the Earth's circumference",
        ),
        (dict(duration=1e308), "more than the limit"),
        (dict(duration=0.0), "duration: must be finite and positive"),
        (dict(distances=[20000.0, 10000.0]), "distances: must increase"),
        # (its lead starts the windows long before the origin; `arrays` reaches
        # the frequency step)
        (dict(max_frequency=1e-5, duration=1e5), "needs an FFT of more than"),
        (dict(distances=[]), "non-empty"),
        (dict(source_depths=[np.nan]), "source_depths: must be finite"),
        (dict(distances=[0.0, 1000.0]), "distances: must be finite and > 0"),
        (dict(components=["ZZZ"]), "unknown component"),
        (dict(components=["ZSS", "ZSS"]), "given twice"),
        (dict(settings={"slw": (1.0, 0.0, 0.0, 0.0)}), "slw"),
        (dict(settings={"vp_res": 0.1}), "unless sw_flat_earth_transform is on"),
    ],
)
def test_bad_inputs_raise_value_error(change, message):
    kw = dict(velocity_model=MODEL, **GRID, sampling_rate=5.0, duration=4.8) | change
    with pytest.raises(ValueError, match=message):
        greens.qseis.compute(**kw)


def test_the_binding_checks_its_starts():
    with pytest.raises(ValueError, match="starts: must have shape"):
        _binding(t0=np.zeros((1, 1, 2)))
    with pytest.raises(ValueError, match="before its first P arrival"):
        arrays(t0=np.full((1, 1, 2), 5.0))
    # A period of max_frequency before P (2.13 s at 10 km), not less.
    tp = p_times(**GRID)
    arrays(t0=tp - 0.4)
    with pytest.raises(ValueError, match=r"less than 1 / max_frequency \(0\.400 s\)"):
        arrays(t0=tp - 0.35)


def test_bad_model_kinds():
    old = layers_dataset(layered_model([0.0], [5000.0], [2900.0], density=[2600.0]))
    for other in ([1.0], old):
        with pytest.raises(TypeError, match=r"seis\.core\.velocity\.layered_model"):
            greens.qseis.compute(other, **GRID, sampling_rate=5.0)


def test_settings_are_read_only_and_checked_by_the_binding():
    with pytest.raises(TypeError):
        greens.qseis.SETTINGS["isurf"] = 2  # type: ignore[index]
    assert set(greens.qseis.legacy.SETTINGS) - set(greens.qseis.SETTINGS) == {
        "sw_algorithm",
        "wavelet_duration",
    }
    with pytest.raises(TypeError, match="unexpected keyword"):
        _qseis.check_params(sampling=1.0)
    with pytest.raises(ValueError, match="sw_algorithm"):
        _qseis.check_params(True, sw_algorithm=5)


def test_too_many_sublayers():
    """Issue #129: the time of a first arrival grows with the square of the
    sublayers, so there is a limit, and the error says how many there are."""
    model = pd.DataFrame(
        {
            "depth": [0.0, 20000.0],
            "vp": [4000.0, 8000.0],
            "vs": [2300.0, 4600.0],
            "density": [2700.0, 2700.0],
            "qp": [500.0, 500.0],
            "qs": [250.0, 250.0],
        }
    )
    model = model.rename(columns={"depth": "top"})
    kw = dict(source_depths=[10.0], distances=[1000.0], layers=False, dt=1 / 8000.0)
    with pytest.raises(ValueError, match=r"sublayers .*at most 8192, got 4\d{4}"):
        p_times(model, **kw, vp_res=1e-7, vs_res=1e-7, ro_res=1e-7)
    assert np.isfinite(p_times(model, **kw)).all()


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
    out = arrays(components=COMPONENTS)
    t = np.arange(out["data"].shape[-1]) * out["dt"]
    # P reaches 10 km after more than 10 km / 7 km/s; the band rings
    # before it, falling off within a period of max_frequency (0.4 s). Each
    # trace below TOLERANCE_EARLY of its own peak.
    traces = out["data"][0, 0, 0]
    early = traces[:, t < 10000.0 / 7000.0 - 0.3]
    ratio = np.abs(early).max(axis=1) / np.abs(traces).max(axis=1)
    assert ratio.max() < TOLERANCE_EARLY, dict(zip(COMPONENTS, ratio, strict=True))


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


WHOLE_SPACE = dict(vp=6000.0, vs=3464.0, density=2700.0)
WHOLE_SPACE_GRID = dict(
    source_depths=[10000.0],
    distances=[4000.0, 8000.0, 12000.0],
    receiver_depths=[0.0, 3000.0],
    sampling_rate=20.0,
    duration=9.0,
)


def _whole_space(legacy=False, **settings):
    """QSEIS with the free surface filtered out and greens.wholespace."""
    model = pd.DataFrame(
        {"top": [0.0]}
        | {k: [v] for k, v in WHOLE_SPACE.items()}
        | {"qp": [np.inf], "qs": [np.inf]}
    )
    engine = greens.qseis.legacy if legacy else greens.qseis
    [q] = engine.compute(model, settings={"isurf": 1} | settings, **WHOLE_SPACE_GRID)
    [w] = greens.wholespace.compute(**WHOLE_SPACE, **WHOLE_SPACE_GRID)
    return q, w


def test_a_homogeneous_model_without_surface_is_the_whole_space():
    # Aligned on time after the origin and both convolved with a 1 s
    # triangle (their band limits differ). Within TOLERANCE_WHOLE_SPACE of
    # each trace's peak: the periodic sources of QSEIS's wavenumber sum
    # leave the forces' static field off by up to 4 % here (observed at
    # most 3.7 % of the peak, THF).
    q, w = _whole_space()
    dt = 0.05
    triangle = np.convolve(np.ones(20), np.ones(20)) / 400.0
    for c in COMPONENTS:
        for j, k in np.ndindex(2, 3):
            a, b = (
                x.select(component=c).data[0, j, k, 0].astype(float) for x in (q, w)
            )
            ta = q.get_array("t0")[0, j, k] + dt * np.arange(a.size)
            tb = w.get_array("t0")[0, j, k] + dt * np.arange(b.size)
            t = tb[(tb >= ta[0] - 1e-9) & (tb <= ta[-1] + 1e-9)]
            sa, sb = (
                np.convolve(np.interp(t, tx, x), triangle)[: t.size]
                for tx, x in ((ta, a), (tb, b))
            )
            err = np.abs(sa - sb).max() / np.abs(sb).max()
            assert err < TOLERANCE_WHOLE_SPACE, (c, j, k, err)


def _band(data, rate, band):
    kind = "bandpass" if np.ndim(band) else "lowpass"
    sos = butter(4, band, kind, fs=rate, output="sos")
    return sosfiltfilt(sos, data.astype(float), padtype="constant")


def _off_the_whole_space(rate, band, **grid):
    """The largest difference of `greens.qseis` without the free surface from
    `greens.wholespace`, low- or band-passed well inside the store's band, as
    a part of the largest trace of the same source kind and distance.
    `greens.wholespace` samples 20 times as fast, as its samples are means."""
    medium = {k: [v] for k, v in WHOLE_SPACE.items()}
    model = pd.DataFrame({"top": [0.0]} | medium | {"qp": [np.inf], "qs": [np.inf]})
    [q] = greens.qseis.compute(
        model, **grid, components=COMPONENTS, sampling_rate=rate, settings={"isurf": 1}
    )
    [w] = greens.wholespace.compute(
        **WHOLE_SPACE, **grid, components=COMPONENTS, sampling_rate=20 * rate
    )
    np.testing.assert_allclose(q.get_array("t0"), w.get_array("t0"), atol=1e-9)
    a = _band(q.data, rate, band)
    b = _band(w.data, 20 * rate, band)[..., ::20]
    n = min(a.shape[-1], b.shape[-1])
    err = np.abs(a[..., :n] - b[..., :n]).max(axis=-1)
    peak = np.abs(b[..., :n]).max(axis=-1)
    force = np.array([c.endswith("F") for c in COMPONENTS])
    return max(
        (err[..., kind] / peak[..., kind].max(-1, keepdims=True)).max()
        for kind in (force, ~force)
    )


@pytest.mark.parametrize(
    ("depths", "distances", "rate", "band", "before", "after"),
    [
        ([500.0], [500.0, 1000.0, 2000.0], 10.0, 1.0, 3.0, 6.0),
        ([2e3, 4e3, 6e3, 1e4], [1e4, 3e4], 0.5, (0.02, 0.1), 60.0, 120.0),
    ],
    ids=["near", "narrow"],
)
def test_near_sources_and_narrow_bands_are_the_whole_space(
    depths, distances, rate, band, before, after
):
    # Observed 3.2 % near and 3.1 % narrow; 62 % and 55 % with a taper a
    # wavelength at the Nyquist frequency wide.
    grid = dict(source_depths=depths, distances=distances, lead=before, duration=after)
    assert _off_the_whole_space(rate, band, **grid) < 0.04


def test_a_near_station_leaves_far_traces_alone():
    # Observed 3.4 %. Tapered and summed as the nearest distance is, RDD
    # 100 km away was 32 times its peak off, from the rounding of the kernels
    # at high wavenumbers; with a taper a wavelength wide the traces 100 m
    # away were 100 % off.
    grid = dict(
        source_depths=[5000.0],
        receiver_depths=[4900.0],
        distances=[100.0, 10000.0, 100000.0],
        lead=8.0,
        duration=60.0,
    )
    assert _off_the_whole_space(2.0, 0.2, **grid) < 0.04


def test_a_band_to_half_the_nyquist_frequency_does_not_ring():
    # The default band at 20 Hz: flat to 5 Hz, zero at 10 Hz. Once the
    # waves have passed, the traces stay at the static displacement of
    # the whole space (observed: the last samples change by 1.5e-4 of the
    # peak; the statics within 0.07 % of it for the moment tensors, 2.5 % for
    # the forces, from the periodic sources). QSEIS's wavelet of 2 samples
    # (legacy), cut at the Nyquist frequency, rings there by 10 %.
    def tail_and_static(q, w):
        v = q.data.astype(float)
        peak = np.abs(v).max(axis=-1)
        tail = np.abs(np.diff(v[..., -10:], axis=-1)).max(axis=-1) / peak
        return tail, np.abs(q.get_array("static") - w.get_array("static")) / peak

    tail, static = tail_and_static(*_whole_space())
    assert tail.max() < 1e-3
    assert static[..., :10].max() < 3e-3
    assert static[..., 10:].max() < 0.03
    tail, _ = tail_and_static(*_whole_space(legacy=True, wavelet_duration=2.0))
    assert tail.max() > 0.05


@pytest.mark.parametrize("duration", [30.0, 140.0])
def test_long_windows_match_hspec96_in_a_crust(duration):
    # The two engines at the same starts (hspec96's, 4 periods before P),
    # band and sampling, in a crust over a mantle without attenuation (their
    # attenuation laws differ). Within 2 % of the largest trace of each
    # source kind (observed 0.37 % at 30 s and 0.72 % at 140 s). With a
    # fixed sample_rate of 10, the former default, QSEIS's periodic
    # images of the source arrived in the 140 s window: 31 % off.
    crust = pd.DataFrame(
        {
            "top": [0.0, 2000.0, 20000.0],
            "vp": [4500.0, 6000.0, 7800.0],
            "vs": [2600.0, 3460.0, 4400.0],
            "density": [2400.0, 2700.0, 3300.0],
            "qp": [np.inf] * 3,
            "qs": [np.inf] * 3,
        }
    )
    kw = dict(
        source_depths=[8000.0],
        distances=[3000.0, 8000.0, 20000.0],
        sampling_rate=10.0,
        duration=duration,
        max_frequency=1.0,
    )
    h = hspec96_arrays(crust, lead=4.0, **kw)
    q = qseis_arrays([crust[c] for c in MODEL_COLUMNS], t0=h["t0"], **kw)
    assert q["max_frequency"] == h["max_frequency"] == 1.0
    names = list(h["components"])
    order = [list(q["components"]).index(c) for c in names]
    a, b = q["data"][0, 0][:, order], h["data"][0, 0]
    force = np.array([c.endswith("F") for c in names])
    for kind in (force, ~force):
        err = np.abs(a[:, kind] - b[:, kind]).max() / np.abs(b[:, kind]).max()
        assert err < 0.02, err


def test_a_narrow_band_matches_hspec96_in_a_crust():
    # Velocity from 0.02 to 0.1 Hz of a source under slower layers, without
    # the dispersion of attenuation (which QSEIS leaves out). The relative
    # L2 difference of every trace, weak ones too, is within 4 % (observed
    # 2.3 % at 10 km, 1.0 % at 30 km; 148 % and 20 % with the wavenumbers of
    # the fastest layer and a taper a wavelength wide).
    model = pd.DataFrame(
        {
            "top": [0.0, 2000.0, 4000.0, 6000.0, 20000.0, 33000.0],
            "vp": [4500.0, 5400.0, 5800.0, 6200.0, 6800.0, 8000.0],
            "vs": [2600.0, 3100.0, 3350.0, 3600.0, 3900.0, 4500.0],
            "density": [2400.0, 2600.0, 2700.0, 2800.0, 2900.0, 3300.0],
            "qp": [200.0, 300.0, 400.0, 600.0, 800.0, 1000.0],
            "qs": [100.0, 150.0, 200.0, 300.0, 400.0, 500.0],
        }
    )
    kw = dict(
        source_depths=[10000.0],
        distances=[10000.0, 30000.0],
        sampling_rate=0.5,
        components=COMPONENTS,
        lead=60.0,
        duration=120.0,
    )
    [q] = greens.qseis.compute(model, **kw)
    [h] = greens.hspec96.compute(model, **kw, settings={"causal_q": False})
    np.testing.assert_allclose(q.get_array("t0"), h.get_array("t0"), atol=1e-9)
    a, b = (_band(np.gradient(x.data, axis=-1), 0.5, (0.02, 0.1)) for x in (q, h))
    err = np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)
    assert err.max() < 0.04, err


def test_gradient_nodes_equal_layers_without_gradients():
    nodes = arrays(
        [
            [0.0, 2000.0, 2000.0, 10000.0, 10000.0],
            *(np.repeat(values, 2)[:-1] for values in LAYERS[1:]),
        ],
        layers=False,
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
        kw.pop("t0", np.zeros((len(sd), len(rd), len(d)))),
        **kw,
    )


def test_inputs_are_not_copied_and_outputs_are_moved():
    model = [np.ascontiguousarray(m) for m in LAYERS]
    sd, rd, d = np.array([5000.0]), np.array([0.0]), np.array([10000.0, 20000.0])
    t0 = np.zeros((1, 1, 2))
    out = _qseis.compute(
        model,
        sd,
        rd,
        d,
        ["ZSS"],
        0.1,
        64,
        t0,
        _debug_input_addresses=True,
    )
    names = ("depth", "vp", "vs", "density", "qp", "qs")
    want = {n: _data_address(m) for n, m in zip(names, model, strict=True)}
    want |= {"source_depths": _data_address(sd), "receiver_depths": _data_address(rd)}
    want |= {"distances": _data_address(d), "t0": _data_address(t0)}
    assert out["_input_addresses"] == want
    for key in ("data", "t0", "static"):
        assert out[key].flags.owndata is False and out[key].base is not None, key


def test_binding_checks_its_arguments():
    with pytest.raises(ValueError, match="model: must be 6 arrays"):
        _binding(model=LAYERS[:5])
    with pytest.raises(ValueError, match="dtype float64"):
        _qseis.compute(
            [m.astype(np.float32) for m in LAYERS],
            *[np.ones(1)] * 3,
            ["ZSS"],
            0.1,
            4,
            np.zeros((1, 1, 1)),
        )
    with pytest.raises(ValueError, match="n: must not be negative"):
        _binding(n=-1)
    with pytest.raises(ValueError, match="at least 2 samples"):
        _binding(n=1)
    with pytest.raises(ValueError, match="strictly increasing"):
        _binding(model=[np.array([0.0, 0.0]), *[np.ones(2)] * 5])
    with pytest.raises(ValueError, match="not decrease"):
        _binding(model=[np.array([1.0, 0.0]), *[np.ones(2)] * 5], layers=False)
    with pytest.raises(ValueError, match="number of samples: must be at most"):
        _binding(n=_qseis.LIMITS["max_samples"] + 1)
    # Strided inputs are read (copied) correctly.
    strided = np.array([3000.0, -1.0, 5000.0, -1.0])[::2]
    assert not strided.flags.c_contiguous
    got = _binding(sd=strided)["data"]
    np.testing.assert_array_equal(got, _binding(sd=strided.copy())["data"])
    assert got.shape == (2, 1, 1, 1, 64)
    tp = _qseis.first_p_times(LAYERS, strided, np.zeros(1), np.ones(1), dt=0.1)
    np.testing.assert_array_equal(
        tp, _qseis.first_p_times(LAYERS, strided.copy(), np.zeros(1), np.ones(1))
    )
    with pytest.raises(ValueError, match="model: must be 6 arrays"):
        _qseis.first_p_times(LAYERS[:5], strided, np.zeros(1), np.ones(1))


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
        comps=draw(st.lists(st.sampled_from([*COMPONENTS, "X"]), max_size=3)),
        dt=draw(st.one_of(st.floats(0.01, 1.0), anything)),
        n=draw(st.integers(-2, 40)),
        layers=draw(st.booleans()),
        sw_algorithm=draw(st.integers(0, 5)),
        start=draw(st.floats(-5.0, 5.0)),
        legacy=draw(st.booleans()),
        wavelet_duration=draw(st.one_of(st.none(), st.floats(0.0, 8.0))),
        max_frequency=draw(st.one_of(st.none(), anything)),
        isurf=draw(st.integers(0, 3)),
    )


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(calls())
def test_fuzz_binding_raises_value_error_or_succeeds(call):
    shape = [len(call[k]) for k in ("sd", "rd", "d")]
    call["t0"] = np.full(shape, call.pop("start"))
    try:
        out = _binding(**call)
    except ValueError:
        return
    assert np.isfinite(out["data"]).all()
    assert out["data"].shape[-1] == call["n"]


SCRIPT = """
import pickle, sys
from greens_helpers import qseis_arrays
model = [[0.0, 2000.0], [4000.0, 6000.0], [2300.0, 3500.0],
         [2500.0, 2800.0], [200.0, 500.0], [100.0, 250.0]]
out = [qseis_arrays(
    model, source_depths=[3000.0, 6000.0], receiver_depths=[0.0, 500.0],
    distances=[5000.0, 15000.0], sampling_rate=10.0, duration=8.0, **kw,
)["data"] for kw in ({}, {"sw_algorithm": 2, "isurf": 1, "legacy": True})]
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    run_with_threads(SCRIPT, threads=("1", "4", None), path=[HERE])


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import pandas as pd\n"
        "from seis import greens\n"
        "m = pd.DataFrame({'top': [0.0], 'vp': [6000.0], 'vs': [3500.0],\n"
        "    'density': [2700.0], 'qp': [500.0], 'qs': [250.0]})\n"
        "greens.qseis.compute(m, source_depths=[5000.0], distances=[1e4],\n"
        "    sampling_rate=10.0, duration=4.4)\n",
        threads=3,
    )
