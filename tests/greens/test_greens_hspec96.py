"""greens.hspec96: the layered-model engine against the whole space, its
Python API and its binding (zero copy, fuzzing, thread counts)."""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from seis._seis import hspec96 as _hspec96
from seis._seis.common import _data_address
from shared import Draws, layers_dataset, run_fuzz, run_with_threads, slow

import seis
from seis import greens
from seis import io as sio
from seis.core.velocity import layered_model, layered_to_grid
from seis.greens import hspec96
from seis.test import assert_runs_on_seis_pool
from seis.warnings import WavenumberCapWarning

MEDIUM = {"vp": 6000.0, "vs": 3464.0, "density": 2700.0}
COMPONENTS = greens.MOMENT_COMPONENTS + greens.FORCE_COMPONENTS
MOMENT, FORCE = set(greens.MOMENT_COMPONENTS), set(greens.FORCE_COMPONENTS)


def whole_space_model() -> pd.DataFrame:
    """One layer, with the half-space boundary at its top too."""
    return pd.DataFrame(
        {
            "top": [0.0],
            **{k: [v] for k, v in MEDIUM.items()},
            "qp": [np.inf],
            "qs": [np.inf],
        }
    )


def crust() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "top": [0.0, 2000.0, 20000.0],
            "vp": [4500.0, 6000.0, 7800.0],
            "vs": [2600.0, 3460.0, 4400.0],
            "density": [2400.0, 2700.0, 3300.0],
            "qp": [200.0, 600.0, 1000.0],
            "qs": [100.0, 300.0, 500.0],
        }
    )


def _samples(block: seis.Patch, component: str, n: int, skip: int = 0) -> np.ndarray:
    """Samples ``skip`` to ``skip + n`` of a basis trace, its static value
    after its window."""
    trace = block.select(component=component)
    out = np.full(n, trace.get_array("static").item())
    values = trace.data.ravel()[skip : skip + n]
    out[: len(values)] = values
    return out


def _smooth(x: np.ndarray, half: int) -> np.ndarray:
    """Twice a unit-area triangle of half-width ``half`` samples."""
    w = np.convolve(np.ones(half), np.ones(half))
    w = np.convolve(w, w)
    return np.convolve(x, w / w.sum(), mode="valid")


# The largest difference after two 1 s triangles, relative to the largest
# value among the components of the same source kind (moment or force):
# measured 0.3, 0.8, 0.08 and 0.02 % at 50 Hz.
WHOLE_SPACE_TOLERANCE = 0.02


@pytest.mark.parametrize(
    ("source_depth", "receiver_depth", "distance"),
    [
        (3000.0, 16000.0, 12000.0),
        (20000.0, 4000.0, 15000.0),
        (10000.0, 10000.0, 20000.0),
        # at one depth near the source, where the trends of hspec96's own
        # forms left the near field to the lowest wavenumbers
        (10000.0, 10000.0, 100.0),
    ],
)
def test_matches_the_whole_space(source_depth, receiver_depth, distance):
    """The sign and orientation test of every basis trace (the contract):
    a homogeneous model with half-space boundaries is the whole space.
    Ours starts a second earlier on the same samples (a band-limited trace
    needs a lead before its first arrival), so they are compared sample by
    sample after the same smoothing (the whole space's samples are means
    over a sample, ours band-limited)."""
    rate = 50.0
    kw = dict(
        source_depths=[source_depth],
        distances=[distance],
        receiver_depths=[receiver_depth],
        sampling_rate=rate,
    )
    exact = greens.wholespace.compute(**MEDIUM, duration=12.0, **kw)[0]
    ours = hspec96.compute(
        whole_space_model(),
        duration=12.0,
        top_boundary="halfspace",
        lead=float(exact.attrs["lead"]) + 1.0,
        **kw,
    )[0]
    n = int(12.0 * rate)
    half = int(rate / 2)
    a = {c: _smooth(_samples(ours, c, n, skip=int(rate)), half) for c in COMPONENTS}
    b = {c: _smooth(_samples(exact, c, n), half) for c in COMPONENTS}
    scale = {
        kind: max(np.abs(b[c]).max() for c in kind)
        for kind in (frozenset(MOMENT), frozenset(FORCE))
    }
    for c in COMPONENTS:
        s = scale[frozenset(MOMENT) if c in MOMENT else frozenset(FORCE)]
        err = np.abs(a[c] - b[c]).max() / s
        assert err < WHOLE_SPACE_TOLERANCE, (c, err)


def test_store_blocks_and_manifest():
    store = hspec96.compute(
        crust(),
        source_depths=[5000.0, 8000.0],
        distances=[5000.0, 10000.0, 30000.0],
        sampling_rate=[(0.0, 10.0), (20000.0, 5.0)],
        duration=[(0.0, 15.0), (20000.0, 25.0)],
        components=["ZSS", "THF"],
    )
    blocks = list(store)
    assert len(store) == len(blocks) == 2
    assert blocks[0].shape == (2, 1, 2, 2, 151)
    assert blocks[1].shape == (2, 1, 1, 2, 126)
    assert blocks[0].get_array("component").to_pylist() == ["ZSS", "THF"]
    # the flat band, half the Nyquist frequency
    assert store.index["max_frequency"].tolist() == [2.5, 1.25]
    # four periods of the lowest
    assert store.index["lead"].tolist() == [4.0 / 1.25] * 2
    manifest = store.manifest
    assert manifest["engine"] == "hspec96"
    pd.testing.assert_frame_equal(store.model, crust())
    import json

    params = json.loads(manifest["parameters"])
    assert params["reduction_velocity"] is None and params["alp"] == 2.5
    assert [b["sampling_rate"] for b in params["blocks"]] == [10.0, 5.0]
    assert all(b["xleng"] > 2 * 30000.0 for b in params["blocks"])


@pytest.mark.parametrize("kw", [{}, {"max_frequency": 0.5}])
def test_both_engines_start_and_end_their_traces_alike(kw):
    """Four periods of ``max_frequency`` before the first P arrival, to 1.25
    times the time of the slowest wave after it; so their stores join."""
    kw = dict(
        source_depths=[5000.0, 8000.0],
        distances=[5000.0, 30000.0, 60000.0],
        sampling_rate=[(0.0, 8.0), (40000.0, 4.0)],
        components=["ZEX"],
        **kw,
    )
    stores = [engine.compute(crust(), **kw) for engine in (hspec96, greens.qseis)]
    for one, other in zip(*stores, strict=True):
        assert one.shape == other.shape
        assert one.attrs["lead"] == other.attrs["lead"]
        np.testing.assert_array_equal(one.get_array("t0"), other.get_array("t0"))
        rate = 1.0 / float(one.get_coord("time").step)
        slowest = np.hypot(one.get_array("distance").max(), 8000.0) / 2600.0
        after = (one.shape[-1] - 1) / rate - one.attrs["lead"] - 1.25 * slowest
        assert 0.0 <= after + 1e-9 < 1.0 / rate + 1e-9


@pytest.mark.parametrize("engine", [hspec96, greens.qseis])
def test_the_default_traces_hold_the_waves(engine):
    """Low frequencies pass long after the S arrival at 5.9 s: with the end at
    1.25 times that, the velocity peaked at the last sample."""
    model = crust().iloc[:1].assign(vp=6000.0, vs=3500.0)
    kw = dict(source_depths=[5e3], distances=[20e3], sampling_rate=10.0)
    kw |= dict(max_frequency=0.2, components=greens.MOMENT_COMPONENTS)
    default, long = (
        np.diff(engine.compute(model, duration=t, **kw)[0].data[0, 0, 0])
        for t in (None, 50.0)
    )
    peak = np.abs(long).max()
    assert np.abs(default[:, -1]).max() < 0.1 * peak
    assert np.abs(long[:, default.shape[1] :]).max() < 0.1 * peak


@pytest.mark.parametrize("engine", [hspec96, greens.qseis])
def test_a_lead_or_a_duration_too_short(engine):
    kw = dict(
        source_depths=[8000.0],
        distances=[60000.0],
        sampling_rate=1.0,
        max_frequency=0.1,
        components=["ZEX"],
    )
    with pytest.raises(ValueError, match=r"30 s hold no wave.*40 s before.*add these"):
        engine.compute(crust(), duration=30.0, **kw)
    with pytest.raises(ValueError, match=r"lead|max_frequency \(10"):
        engine.compute(crust(), duration=30.0, lead=5.0, **kw)
    (block,) = engine.compute(crust(), duration=30.0, lead=10.0, **kw)
    assert block.attrs["lead"] == 10.0


def test_a_duration_too_short_with_a_reduction_velocity():
    """The traces start 40 s before the origin time, 50 s before the P wave."""
    kw = dict(source_depths=[8e3], distances=[60e3], reduction_velocity=np.inf)
    kw |= dict(sampling_rate=1.0, max_frequency=0.1, components=["ZEX"])
    for duration in (30.0, 45.0):
        with pytest.raises(ValueError, match=r"hold no wave.* 5\d\.\d+ s before"):
            hspec96.compute(crust(), duration=duration, **kw)
    assert hspec96.compute(crust(), duration=80.0, **kw)[0].shape[-1] == 81


def test_inf_parameters_are_kept_as_text_and_default_duration():
    store = hspec96.compute(
        crust(),
        source_depths=[8000.0],
        distances=[10000.0],
        sampling_rate=4.0,
        reduction_velocity=np.inf,
        components=["ZEX"],
    )
    import json

    params = json.loads(store.manifest["parameters"])
    assert params["reduction_velocity"] == "inf"
    # from the lead before the origin time, four periods of 1 Hz
    want = 4.0 + 1.25 * np.hypot(10000.0, 8000.0) / 2600.0
    assert store[0].shape[-1] == np.ceil(want * 4.0) + 1


@pytest.mark.parametrize("name", ["top.csv", "depth.csv", "model.parquet"])
def test_a_model_file(tmp_path, name):
    kw = dict(source_depths=[8000.0], distances=[10000.0], sampling_rate=4.0)
    kw |= dict(duration=8.0, components=["ZDD"])
    m, path = crust(), tmp_path / name
    if name == "model.parquet":
        columns = {c: m[c] for c in m.columns if c != "top"}
        sio.write_velocity_model(layered_model(m["top"], **columns), path)
    else:
        m.rename(columns={"top": path.stem}).to_csv(path, index=False)
    got, want = hspec96.compute(path, **kw), hspec96.compute(m, **kw)
    assert got.store_id == want.store_id
    assert got[0] == want[0]


def test_a_model_file_without_density(tmp_path):
    crust().drop(columns=["density"]).to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(ValueError, match="it has no density"):
        hspec96.compute(
            tmp_path / "m.csv",
            source_depths=[8000.0],
            distances=[1e4],
            sampling_rate=4.0,
        )


def test_model_forms():
    m = crust()
    kw = dict(
        source_depths=[8000.0], distances=[10000.0], sampling_rate=4.0, duration=8.0
    )
    kw["components"] = ["ZDD"]
    want = hspec96.compute_arrays(m, **kw)["data"]
    by_depth = m.rename(columns={"top": "depth"})
    np.testing.assert_array_equal(hspec96.compute_arrays(by_depth, **kw)["data"], want)
    model = layered_model(**by_depth)
    np.testing.assert_array_equal(hspec96.compute_arrays(model, **kw)["data"], want)
    with pytest.raises(ValueError, match="no density, qs"):
        hspec96.compute_arrays(m.drop(columns=["density", "qs"]), **kw)
    grid = layered_to_grid(model, *[[0.0, 1000.0]] * 3, "SIMPLE 35 -117 0")
    with pytest.raises(ValueError, match="1D velocity models only"):
        hspec96.compute_arrays(grid, **kw)
    for other in (layers_dataset(model), [1, 2, 3]):
        with pytest.raises(TypeError, match=r"layered_model\(\)"):
            hspec96.compute_arrays(other, **kw)
    fluid = m.assign(vs=[0.0, 3460.0, 4400.0])
    with pytest.raises(ValueError, match="fluid layers"):
        hspec96.compute_arrays(fluid, **kw)
    with pytest.raises(ValueError, match="fluid layers"):
        hspec96.compute_arrays(fluid, **{**kw, "duration": None})


@pytest.mark.parametrize(
    ("kw", "error", "match"),
    [
        ({"sampling_rate": 0.0}, ValueError, "sampling_rate: must be finite"),
        ({"duration": np.nan}, ValueError, "duration: must be finite and positive"),
        ({"source_depths": []}, ValueError, "non-empty"),
        ({"distances": [[1.0]]}, ValueError, "non-empty 1-D"),
        ({"components": ["ZZZ"]}, ValueError, "unknown component"),
        ({"top_boundary": "open"}, ValueError, "'free', 'halfspace' or 'rigid'"),
        ({"bottom_boundary": 3}, ValueError, "bottom_boundary: expected a str"),
        ({"alp": -1.0}, ValueError, "alp: must be finite and positive"),
        ({"source_depths": [-5.0]}, ValueError, "not negative"),
        # finite, but the traces end at no finite time
        (
            {
                "sampling_rate": 1e-308,
                "duration": 1.6e308,
                "lead": 0.0,
                "legacy_hspec96": True,
            },
            ValueError,
            "end at a finite time",
        ),
    ],
)
def test_bad_inputs_raise(kw, error, match):
    base = dict(
        source_depths=[8000.0], distances=[10000.0], sampling_rate=4.0, duration=8.0
    )
    with pytest.raises(error, match=match):
        hspec96.compute_arrays(crust(), **{**base, **kw})


def test_legacy_switch_changes_the_traces():
    kw = dict(
        source_depths=[8000.0],
        distances=[10000.0],
        sampling_rate=10.0,
        duration=12.0,
        components=["ZDD"],
        xleng=400000.0,
    )
    new = hspec96.compute_arrays(crust(), **kw)
    old = hspec96.compute_arrays(crust(), legacy_hspec96=True, **kw)
    assert new["xleng"] == old["xleng"] == 400000.0
    assert not np.array_equal(new["data"], old["data"])
    assert not np.array_equal(new["static"], old["static"])


def test_defaults_and_check_params():
    assert dict(hspec96.DEFAULTS) == _hspec96.DEFAULTS
    assert hspec96.DEFAULTS["top_boundary"] == "free"
    assert hspec96.DEFAULTS["xleng"] is None
    with pytest.raises(TypeError):
        hspec96.DEFAULTS["alp"] = 1.0
    _hspec96.check_params(alp=3.0, top_boundary="rigid")
    with pytest.raises(TypeError, match="nonsense"):
        _hspec96.check_params(nonsense=1)
    with pytest.raises(ValueError, match="reduction_velocity: must be positive"):
        _hspec96.check_params(reduction_velocity=0.0)
    assert list(COMPONENTS) == _hspec96.COMPONENTS
    assert _hspec96.TAPER == 0.5 and _hspec96.MAX_SAMPLES == 1 << 24


def _binding_args(sd, rd, d, n=16, components=("ZSS",)):
    m = crust()
    return [
        *(m[c].to_numpy() for c in greens.MODEL_COLUMNS),
        sd,
        rd,
        d,
        0.25,
        n,
        list(components),
    ]


def test_inputs_are_not_copied():
    sd, rd, d = np.array([8000.0]), np.array([0.0, 100.0]), np.array([5000.0, 9000.0])
    out = _hspec96.compute(*_binding_args(sd, rd, d), _debug_input_addresses=True)
    assert out["_input_addresses"] == {
        "source_depths": _data_address(sd),
        "receiver_depths": _data_address(rd),
        "distances": _data_address(d),
    }
    assert "_input_addresses" not in _hspec96.compute(*_binding_args(sd, rd, d))


def test_outputs_are_moved_and_strided_grids_work():
    d = np.array([5000.0, 0.0, 9000.0])
    out = _hspec96.compute(*_binding_args(np.array([8000.0]), np.array([0.0]), d[::2]))
    for key in ("data", "t0", "static"):
        assert out[key].flags.owndata is False and out[key].base is not None, key
    assert out["data"].shape == (1, 1, 2, 1, 16)
    assert out["t0"].shape == (1, 1, 2) and out["static"].shape == (1, 1, 2, 1)
    same = _hspec96.compute(
        *_binding_args(
            np.array([8000.0]), np.array([0.0]), np.ascontiguousarray(d[::2])
        )
    )
    np.testing.assert_array_equal(out["data"], same["data"])
    # (16 samples padded to 128 periods of the default band, 1 Hz at 4 Hz)
    assert type(out["nfft"]) is int and out["nfft"] == 512


def test_binding_refuses_bad_arrays_and_sizes():
    sd, rd, d = np.array([8000.0]), np.array([0.0]), np.array([5000.0])
    args = _binding_args(sd, rd, d)
    with pytest.raises(ValueError, match="dtype float64"):
        _hspec96.compute(*args[:6], sd.astype(np.float32), *args[7:])
    with pytest.raises(ValueError, match="numpy array"):
        _hspec96.compute(*args[:6], [8000.0], *args[7:])
    with pytest.raises(ValueError, match="n: must be 2 to"):
        _hspec96.compute(*_binding_args(sd, rd, d, n=1))
    with pytest.raises(ValueError, match="too large"):
        big = np.linspace(0.0, 1e5, 2000)
        _hspec96.compute(*_binding_args(big, big, np.array([1.0]), n=1024))


class _Draws(Draws):
    def value(self) -> float:
        """A bad value, or a positive one."""
        return self.choice([np.nan, np.inf, -1.0, 0.0, self.real(1.0, 9000.0)])

    def rarely(self, good, bad):
        """``good()``, or one time in ten ``bad()``."""
        return bad() if self.integer(0, 9) == 0 else good()


def _build(d: _Draws):
    n_layers = d.integer(1, 3)

    def col(lo, hi):
        return np.array(
            [d.rarely(lambda: d.real(lo, hi), d.value) for _ in range(n_layers)]
        )

    top = np.concatenate([[0.0], np.cumsum(col(100.0, 5000.0))[:-1]])
    vs = col(1500.0, 3500.0)
    return {
        "model": [
            top,
            vs * 1.8,
            vs,
            col(2000.0, 3000.0),
            col(50.0, 500.0),
            col(20.0, 200.0),
        ],
        "grid": [
            np.array(
                [d.real(-100.0, 9000.0) for _ in range(d.rarely(lambda: 1, lambda: 0))]
            ),
            np.array([d.real(0.0, 3000.0)]),
            np.array(
                [
                    d.rarely(lambda: d.real(0.0, 9000.0), d.value)
                    for _ in range(d.integer(1, 2))
                ]
            ),
        ],
        "dt": d.rarely(lambda: d.choice([0.2, 0.5]), lambda: d.choice([np.nan, -1.0])),
        "n": d.integer(1, 24),
        "components": d.rarely(
            lambda: [d.choice(COMPONENTS) for _ in range(d.integer(1, 2))],
            lambda: ["ZZZ"],
        ),
        # (a short xleng: the FFT is padded to 128 periods of the band, and
        # the automatic xleng follows it, which costs seconds a call)
        "params": d.rarely(
            lambda: {"xleng": 20000.0},
            lambda: d.choice([{"alp": d.value()}, {"top_boundary": "x"}]),
        ),
    }


def _check(case) -> bool:
    out = _hspec96.compute(
        *case["model"],
        *case["grid"],
        case["dt"],
        case["n"],
        case["components"],
        **case["params"],
    )
    assert np.isfinite(out["data"]).all()
    return True


@pytest.mark.parametrize("sampled", [False, True])
def test_fuzz_binding(sampled):
    # measured 21 of 60
    run_fuzz(_build, _check, (0.2, 0.5), sampled=sampled, max_examples=60, draws=_Draws)


SCRIPT = """
import pickle, sys
import numpy as np, pandas as pd
from seis.greens import hspec96
m = pd.DataFrame({"top": [0.0, 2000.0], "vp": [4500.0, 6000.0],
                  "vs": [2600.0, 3460.0], "density": [2400.0, 2700.0],
                  "qp": [200.0, 600.0], "qs": [100.0, 300.0]})
out = hspec96.compute_arrays(m, source_depths=[3000.0, 6000.0],
                             distances=[2000.0, 8000.0], sampling_rate=4.0,
                             duration=8.0)
sys.stdout.buffer.write(pickle.dumps({k: out[k] for k in ("data", "t0", "static")}))
"""


def test_thread_count_does_not_change_results():
    run_with_threads(SCRIPT, threads=("1", "4", None))


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "from seis._seis import hspec96 as h\n"
        "c = lambda *v: np.array(v, float)\n"
        "h.compute(c(0.0), c(6000.0), c(3464.0), c(2700.0), c(np.inf), c(np.inf),"
        " c(5000.0), c(0.0), c(8000.0), 0.05, 512, ['ZSS'])\n",
        threads=3,
    )


def test_one_lead_for_every_block():
    """Every trace starts the same time before its first P arrival (a
    direct wave in this one-layer model), in every block."""
    store = hspec96.compute(
        whole_space_model(),
        source_depths=[5000.0],
        distances=[2000.0, 30000.0],
        sampling_rate=[(0.0, 8.0), (10000.0, 2.0)],
        duration=[(0.0, 10.0), (10000.0, 30.0)],
        components=["ZEX"],
    )
    # (four periods of the lowest max_frequency)
    leads = [
        np.hypot(b.get_array("distance"), 5000.0) / MEDIUM["vp"]
        - b.get_array("t0").ravel()
        for b in store
    ]
    np.testing.assert_allclose(np.concatenate(leads), hspec96.LEAD_PERIODS / 0.5)
    # a near block ends by its own distance
    store = hspec96.compute(
        whole_space_model(),
        source_depths=[1000.0],
        distances=[1000.0, 100000.0],
        sampling_rate=[(0.0, 10.0), (10000.0, 1.0)],
        components=["ZEX"],
    )
    near = store[0]
    tp = np.hypot(1000.0, 1000.0) / MEDIUM["vp"]
    start = near.get_array("t0").item()
    end = start + (near.shape[-1] - 1) * 0.1
    assert start < tp < 1.25 * np.hypot(1000.0, 1000.0) / MEDIUM["vs"] <= end < 1.0
    with pytest.raises(ValueError, match="sampling_rate is required"):
        hspec96.compute(whole_space_model(), source_depths=[5000.0], distances=[1.0])


def _band(x, rate, lo, hi):
    spec = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(x.shape[-1], 1.0 / rate)
    spec[..., (f < lo) | (f > hi)] = 0.0
    return np.fft.irfft(spec, x.shape[-1], axis=-1)


def test_warns_where_the_wavenumber_cap_limits_the_statics():
    """Forces on a free surface 500 m from a receiver on it: the cap ends
    the sum short of the static (RVF 18 % off Boussinesq's;
    crates/seis-hspec96/tests/free_surface.rs), and one warning per call,
    pointing at the caller, names the pair. From 2 km the sum reaches what
    the static needs."""
    model = whole_space_model()  # (a free surface on top by default)
    kw = dict(source_depths=[0.0, 8000.0], receiver_depths=[0.0])
    kw |= dict(components=["ZVF", "RVF"], duration=10.0)
    message = r"^1 depth pair\(s\) \(source/receiver, m\) end .* the cap\): 0/0$"
    with pytest.warns(WavenumberCapWarning, match=message) as record:
        out = hspec96.compute_arrays(
            model, distances=[500.0, 2000.0], sampling_rate=10.0, **kw
        )
    assert [w.filename for w in record] == [__file__]
    assert out["cap_limited"].tolist() == [[True], [False]]
    # two blocks, both limited: one warning
    with pytest.warns(WavenumberCapWarning, match=message) as record:
        store = hspec96.compute(
            model,
            distances=[500.0, 1000.0, 2000.0],
            sampling_rate=[(0.0, 10.0), (800.0, 5.0)],
            **kw,
        )
    assert len(store) == 2
    assert [w.filename for w in record] == [__file__]
    with warnings.catch_warnings():
        warnings.simplefilter("error", WavenumberCapWarning)
        out = hspec96.compute_arrays(
            model, distances=[2000.0], sampling_rate=10.0, **kw
        )
    assert not out["cap_limited"].any()


@pytest.mark.parametrize(
    ("distance", "rate", "xleng", "depths", "tolerances", "original"),
    [
        (10000.0, 4.0, 400000.0, [0.0, 1.0, 10.0], [0.02, 0.2], [100.0]),
        pytest.param(
            *(10000.0, 10.0, 400000.0, [0.0, 1.0, 10.0], [0.02, 0.2], [1.0, 100.0]),
            marks=slow,
        ),
        pytest.param(
            *(100000.0, 2.0, 1600000.0, [0.0, 10.0, 100.0], [0.05, 0.3], [100.0]),
            marks=slow,
        ),
    ],
)
def test_shallow_sources_under_a_free_surface(
    distance, rate, xleng, depths, tolerances, original
):
    """With a free surface and a surface receiver (the defaults), shallow
    sources vary smoothly with depth down to 0 m (a pair at the same depth,
    whose wavenumber sum the whole-space test checks), and their traces
    match the original's (``legacy_hspec96``) in the band both resolve.

    The wavenumber cap at low frequency must apply to them: without it,
    statics were off by up to 100 times at 1 m to 100 m. The original
    itself is noisy at low frequency within about 10 m of the receiver
    depth (the same loss of precision), so it is compared deeper there."""
    kw = dict(
        distances=[distance],
        sampling_rate=rate,
        duration=distance / 3000.0 + 10.0,
        xleng=xleng,
        lead=2.0,
    )
    ours = hspec96.compute_arrays(crust(), source_depths=depths, **kw)
    force = np.array([c.endswith("F") for c in ours["components"]])
    data, static = ours["data"][:, 0, 0], ours["static"][:, 0, 0]
    for kind in (force, ~force):
        peak = np.abs(data[:, kind]).max()
        # (10 m moves the S arrival by 4 ms, about 10 % of a 2.5 Hz trace)
        for i, tol in enumerate(tolerances, start=1):
            assert np.abs(data[i, kind] - data[0, kind]).max() < tol * peak
            assert np.abs(static[i, kind] - static[0, kind]).max() < tol * peak
    # against the original: velocity (differences, free of the static
    # offset the original keeps) in the band from an eighth to half of the
    # flat band, before the end (where the original's offset wraps)
    ours = hspec96.compute_arrays(crust(), source_depths=original, **kw)
    legacy = hspec96.compute_arrays(
        crust(), source_depths=original, legacy_hspec96=True, **kw
    )
    lo, hi = ours["max_frequency"] / 8.0, ours["max_frequency"] / 2.0
    a = _band(np.diff(ours["data"][:, 0, 0], axis=-1), rate, lo, hi)
    b = _band(np.diff(legacy["data"][:, 0, 0], axis=-1), rate, lo, hi)
    end = int(0.8 * a.shape[-1])
    for kind in (force, ~force):
        err = np.abs(a[:, kind, :end] - b[:, kind, :end]).max()
        assert err < 0.1 * np.abs(b[:, kind]).max()
