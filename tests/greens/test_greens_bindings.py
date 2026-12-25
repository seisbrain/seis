"""The seis._seis.greens bindings: zero copy, and fuzzing (they raise
ValueError or TypeError, never crash)."""

from __future__ import annotations

import contextlib
import warnings

import numpy as np
from greens_helpers import seismograms_arrays, small_store
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import greens as _g
from seis._seis.common import _data_address

from seis.warnings import SeisWarning

D = np.array([0.0, 1000.0, 2000.0])
SD = np.array([3000.0])
RD = np.array([0.0])
MEDIUM = {"vp": 6000.0, "vs": 3464.0, "density": 2700.0}


def moved(arr: np.ndarray) -> bool:
    return arr.flags.owndata is False and arr.base is not None


def _set(dt=0.02, n=40):
    out = _g.wholespace(
        **MEDIUM,
        source_depths=SD,
        receiver_depths=RD,
        distances=D,
        components=list(_g.COMPONENTS),
        dt=dt,
        n=n,
    )
    slots = np.arange(15, dtype=np.int64)
    data = out["data"].reshape(3, 15, n).astype(np.float32)
    static = out["static"].reshape(3, 15).astype(np.float32)
    return (data, out["t0"].reshape(3), static, slots, dt)


SET = _set()


def _synth(sets=(SET,), **kw):
    args = {
        "sets": list(sets),
        "source_offsets": np.array([0, 1], dtype=np.int64),
        "term_kind": np.array([0], dtype=np.int64),
        "term_vector": np.array([[1.0, -1.0, 0.0, 0.5, 0.0, 0.2]]),
        "term_offsets": np.array([0, 1], dtype=np.int64),
        "term_weights": np.array([1.0]),
        "pair_source": np.array([0], dtype=np.int64),
        "pair_origin": np.array([0.0]),
        "pair_azimuth": np.array([30.0]),
        "pair_back_azimuth": np.array([210.0]),
        "corner_set": np.array([[0] + [-1] * 7], dtype=np.int64),
        "corner_node": np.array([[1] + [0] * 7], dtype=np.int64),
        "corner_weight": np.array([[1.0] + [0.0] * 7]),
        "group_offsets": np.array([0, 1], dtype=np.int64),
        "group_rotate": np.array([np.nan]),
        "group_start": np.array([np.nan]),
        "dt": 0.02,
        "quantity": "displacement",
    }
    args.update(kw)
    return _g.synthesize(**args)


def test_inputs_are_not_copied():
    out = _g.wholespace(
        **MEDIUM,
        source_depths=SD,
        receiver_depths=RD,
        distances=D,
        components=["ZSS"],
        dt=0.02,
        _debug_input_addresses=True,
    )
    assert out["_input_addresses"]["distances"] == _data_address(D)
    out = _synth(_debug_input_addresses=True)
    # float32: _data_address takes float64, so compare numpy's pointer.
    assert (
        out["_input_addresses"]["sets[0].data"] == SET[0].__array_interface__["data"][0]
    )
    assert out["_input_addresses"]["sets[0].t0"] == _data_address(SET[1])
    assert (
        out["_input_addresses"]["sets[0].static"]
        == SET[2].__array_interface__["data"][0]
    )
    assert "_input_addresses" not in _synth()


def test_reversed_arrays_are_read_in_order():
    """An array with a negative stride gives the traces of its copy."""
    kw = dict(source_depths=SD, receiver_depths=RD, components=["ZDD"], dt=0.02)
    want = _g.wholespace(**MEDIUM, **kw, distances=D)
    got = _g.wholespace(**MEDIUM, **kw, distances=D[::-1].copy()[::-1])
    np.testing.assert_array_equal(got["data"], want["data"])


def test_outputs_are_moved():
    out = _g.wholespace(
        **MEDIUM,
        source_depths=SD,
        receiver_depths=RD,
        distances=D,
        components=["ZSS"],
        dt=0.02,
    )
    assert all(moved(v) for v in out.values())
    assert all(
        moved(v) for k, v in _synth().items() if k != "n" or isinstance(v, np.ndarray)
    )
    c = _g.corners(SD, RD, D, np.array([[3000.0, 0.0, 500.0]]), "linear")
    assert all(moved(v) for v in c.values())
    assert moved(_g.stf_weights("triangle", 0.01, duration=0.1))
    i = _g.interpolate(
        [SET],
        np.array([[0] + [-1] * 7]),
        np.array([[1] + [0] * 7]),
        np.array([[1.0] + [0.0] * 7]),
        0.02,
    )
    assert moved(i["data"])
    np.testing.assert_array_equal(i["data"], SET[0][1])


sizes = st.integers(0, 4)
reals = st.floats(-1e4, 1e4) | st.sampled_from([np.nan, np.inf, -np.inf, 0.0, 1e300])


def _arr(data, shape, elements=reals, dtype=np.float64):
    return np.asarray(
        data.draw(
            st.lists(
                elements, min_size=int(np.prod(shape)), max_size=int(np.prod(shape))
            )
        ),
        dtype=dtype,
    ).reshape(shape)


def _quiet(call, *args, **kwargs):
    with contextlib.suppress(ValueError, TypeError):
        call(*args, **kwargs)


fuzz = settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)


@fuzz
@given(st.data())
def test_fuzz_wholespace(data):
    n = data.draw(sizes)
    _quiet(
        _g.wholespace,
        data.draw(reals),
        data.draw(reals),
        data.draw(reals),
        source_depths=_arr(data, (data.draw(sizes),)),
        receiver_depths=_arr(data, (data.draw(sizes),)),
        distances=_arr(data, (n,)),
        components=data.draw(
            st.lists(st.sampled_from([*_g.COMPONENTS, "X"]), max_size=3)
        ),
        dt=data.draw(reals),
        n=data.draw(st.none() | st.integers(0, 50)),
    )


@fuzz
@given(st.data())
def test_fuzz_corners_and_stf(data):
    axes = [
        np.sort(_arr(data, (data.draw(sizes),), st.floats(-1e4, 1e4))) for _ in range(3)
    ]
    if data.draw(st.booleans()):
        axes = [_arr(data, (data.draw(sizes),)) for _ in range(3)]
    k = data.draw(sizes)
    points = _arr(data, (k, data.draw(st.sampled_from([3, 2]))))
    _quiet(
        _g.corners,
        *axes,
        points,
        data.draw(st.sampled_from(["linear", "nearest", "x"])),
    )
    kind = data.draw(
        st.sampled_from(["step", "triangle", "boxcar", "brune", "rate", "history", "x"])
    )
    values = _arr(data, (data.draw(sizes),)) if data.draw(st.booleans()) else None
    _quiet(
        _g.stf_weights,
        kind,
        data.draw(reals),
        duration=data.draw(st.none() | reals),
        values=values,
        sampling_rate=data.draw(st.none() | reals),
    )


@fuzz
@given(st.data())
def test_fuzz_synthesize(data):
    p = data.draw(st.integers(0, 3))
    corner_set = _arr(data, (p, 8), st.integers(-2, 1), np.int64)
    corner_node = _arr(data, (p, 8), st.integers(-1, 4), np.int64)
    corner_weight = _arr(data, (p, 8))
    g = data.draw(st.integers(0, 2))
    offsets = np.sort(_arr(data, (g + 1,), st.integers(0, p), np.int64))
    if data.draw(st.booleans()):
        offsets = _arr(data, (g + 1,), st.integers(-1, 4), np.int64)
    other = _set(dt=data.draw(st.sampled_from([0.01, 0.04, 0.02])), n=60)
    _quiet(
        _synth,
        sets=data.draw(st.sampled_from([[SET], [SET, other], [], [(1, 2)]])),
        source_offsets=_arr(data, (data.draw(sizes),), st.integers(-1, 3), np.int64),
        term_kind=_arr(
            data, (data.draw(st.integers(0, 2)),), st.integers(-1, 2), np.int64
        ),
        term_vector=_arr(
            data, (data.draw(st.integers(0, 2)), data.draw(st.sampled_from([3, 6])))
        ),
        term_offsets=_arr(data, (data.draw(sizes),), st.integers(-1, 3), np.int64),
        term_weights=_arr(data, (data.draw(sizes),)),
        pair_source=_arr(data, (p,), st.integers(-1, 2), np.int64),
        pair_origin=_arr(data, (p,)),
        pair_azimuth=_arr(data, (p,)),
        pair_back_azimuth=_arr(data, (p,)),
        corner_set=corner_set,
        corner_node=corner_node,
        corner_weight=corner_weight,
        group_offsets=offsets,
        group_rotate=_arr(data, (g,)),
        group_start=_arr(data, (g,)),
        dt=data.draw(st.sampled_from([0.02, 0.01, 0.03, 0.0, -1.0, np.nan, 1e-300])),
        quantity=data.draw(
            st.sampled_from(["displacement", "velocity", "acceleration", "x"])
        ),
        n=data.draw(st.none() | st.integers(0, 100)),
    )


@fuzz
@given(st.data())
def test_fuzz_public_api(data):
    store = small_store()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        _quiet(
            seismograms_arrays,
            store,
            source_depth=data.draw(reals),
            receiver_depth=data.draw(st.sampled_from([0.0, 1.0, np.nan])),
            distance=_arr(
                data, (data.draw(st.integers(1, 3)),), st.floats(-10, 5000) | reals
            ),
            azimuth=data.draw(reals),
            moment_tensor=data.draw(st.lists(reals, min_size=6, max_size=6)),
            force=data.draw(st.none() | st.lists(reals, min_size=3, max_size=3)),
            source_time_function=data.draw(
                st.sampled_from(["step", "triangle", "brune", "x"])
            ),
            duration=data.draw(st.none() | reals),
            sampling_rate=data.draw(
                st.none() | st.sampled_from([10.0, 50.0, 0.5, 0.0, 1e9])
            ),
            interpolation=data.draw(st.sampled_from(["linear", "nearest"])),
            quantity=data.draw(
                st.sampled_from(["displacement", "velocity", "acceleration"])
            ),
            components=data.draw(st.sampled_from(["ZNE", "ZRT"])),
        )
