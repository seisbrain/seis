"""Huge views of a few bytes: every array a Green's function binding may
copy has a length limit, checked before the copy."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from seis._seis import greens as _greens
from seis._seis import hspec96 as _hspec96
from seis._seis import qseis as _qseis
from seis._seis import response as _response

F, INT = np.float64, np.int64
ONE = np.ones(1)
LAYER = [np.zeros(1), ONE * 6e3, ONE * 3.5e3, ONE * 2.7e3, ONE * 500.0, ONE * 250.0]
LAYER_NAMES = ("top", "vp", "vs", "density", "qp", "qs")
POINTS = {
    "source_depths": ONE * 5e3,
    "receiver_depths": np.zeros(1),
    "distances": ONE * 1e4,
}
#: One pair, one group and one term: a valid call of ``greens.synthesize``.
SYNTHESIZE = {
    "source_offsets": np.array([0, 1]),
    "term_kind": np.zeros(1, INT),
    "term_vector": np.zeros((1, 6)),
    "term_offsets": np.array([0, 1]),
    "term_weights": ONE,
    "pair_source": np.zeros(1, INT),
    "pair_origin": np.zeros(1),
    "pair_azimuth": np.zeros(1),
    "pair_back_azimuth": np.zeros(1),
    "corner_set": np.zeros((1, 8), INT),
    "corner_node": np.zeros((1, 8), INT),
    "corner_weight": np.ones((1, 8)) / 8,
    "group_offsets": np.array([0, 1]),
    "group_rotate": np.zeros(1),
    "group_start": np.zeros(1),
}


def _qseis_model(kw):
    return {"model": [kw.pop(k) for k in LAYER_NAMES], **kw}


#: name: (the call with its array arguments, those arguments)
CALLS = {
    "greens.wholespace": (
        lambda **kw: _greens.wholespace(
            6e3, 3.5e3, 2.7e3, **kw, components=["ZDD"], dt=0.01
        ),
        POINTS,
    ),
    "greens.corners": (
        lambda **kw: _greens.corners(
            **kw, points=np.array([[5e3, 0.0, 1e4]]), method="linear"
        ),
        POINTS,
    ),
    "greens.synthesize": (
        lambda **kw: _greens.synthesize([], **kw, dt=0.01, quantity="displacement"),
        SYNTHESIZE,
    ),
    "hspec96.compute": (
        lambda **kw: _hspec96.compute(**kw, dt=0.1, n=64, components=["ZDD"]),
        {**dict(zip(LAYER_NAMES, LAYER, strict=True)), **POINTS},
    ),
    "qseis.compute": (
        lambda **kw: _qseis.compute(
            **_qseis_model(kw), components=["ZDD"], dt=0.1, n=64, t0=np.zeros((1, 1, 1))
        ),
        {**dict(zip(LAYER_NAMES, LAYER, strict=True)), **POINTS},
    ),
    "qseis.first_p_times": (
        lambda **kw: _qseis.first_p_times(**_qseis_model(kw)),
        {**dict(zip(LAYER_NAMES, LAYER, strict=True)), **POINTS},
    ),
}
ARGUMENTS = [(call, name) for call, (_, kw) in CALLS.items() for name in kw]

huge = st.integers(2**36, 2**44)


def broadcast(values: np.ndarray, n: int) -> np.ndarray:
    """``values`` with its first value (or row) repeated ``n`` times in
    place: ``n`` rows that take no memory, with strides of 0."""
    return np.broadcast_to(values[:1], (n, *values.shape[1:]))


@pytest.mark.parametrize(("call", "name"), ARGUMENTS)
@given(n=huge)
@settings(max_examples=10, deadline=1000)
def test_huge_views_are_refused(call, name, n):
    """``ValueError`` naming the argument (or its group), without
    reading the rows (a deadline) or copying them (half a terabyte at the
    least: the process would abort)."""
    group = {"top": "|depth", "corner_set": "|pair arrays"}.get(name, "")
    group = "|pairs|pair arrays" if name.startswith("pair_") else group
    with pytest.raises(ValueError, match=name + group):
        function, arguments = CALLS[call]
        function(**{**arguments, name: broadcast(arguments[name], n)})


def _node_set(**changes):
    """One set of one node and component with four samples."""
    arrays = {
        "data": np.ones((1, 1, 4), np.float32),
        "t0": np.zeros(1),
        "static": np.ones((1, 1), np.float32),
        "slots": np.zeros(1, INT),
        "dt": 0.02,
    }
    return tuple({**arrays, **changes}.values())


def _synthesize(node_set=None, **changes):
    sets = [_node_set() if node_set is None else node_set]
    corners = {"corner_node": np.zeros((1, 8), INT)}
    return _greens.synthesize(
        sets, **{**SYNTHESIZE, **corners, **changes}, dt=0.01, quantity="displacement"
    )


def _spectrum(**changes):
    """The spectrum of a flat response of 1, with ``changes`` to the columns."""
    ones = (
        "sensitivity sensitivity_frequency gain gain_frequency a0 "
        "normalization_frequency input_rate correction"
    )
    none = (
        "coefficients denominators list_frequency list_amplitude list_phase polynomial"
    )
    columns = dict.fromkeys(ones.split(), ONE) | dict.fromkeys(none.split(), ONE[:0])
    columns |= dict.fromkeys(("kind", "sequence"), np.ones(1, INT))
    columns |= dict.fromkeys(("zeros", "poles"), np.zeros(0, complex))
    names = ("coefficient", "denominator", "list", "zero", "pole", "polynomial")
    columns |= {f"{n}_offsets": np.zeros(2, INT) for n in names}
    columns |= {"input_units": [None], "output_units": [None]}
    frequencies = changes.pop("frequencies", ONE)
    return _response.response_spectrum(
        {**columns, "response_offsets": np.arange(2), **changes}, frequencies, "X"
    )


N = 2**40
#: Arrays that agree with each other, so that only the limit refuses them.
CONSISTENT = {
    "the number of pairs": lambda: _synthesize(
        **{
            k: broadcast(v, N)
            for k, v in SYNTHESIZE.items()
            if k[:4] in ("pair", "corn")
        }
    ),
    "the number of corners": lambda: _synthesize(
        **{
            k: np.broadcast_to(v[:, :1], (1, N))
            for k, v in SYNTHESIZE.items()
            if k.startswith("corner")
        }
    ),
    "the number of terms": lambda: _synthesize(
        term_kind=broadcast(np.zeros(1, INT), N),
        term_vector=broadcast(np.ones((1, 6)), N),
    ),
    "samples per trace of sets.0..data": lambda: _synthesize(
        _node_set(data=np.broadcast_to(np.float32(1), (1, 1, N)))
    ),
    "nodes of sets.0..data": lambda: _synthesize(
        _node_set(
            data=np.broadcast_to(np.float32(1), (N, 1, 4)),
            t0=broadcast(np.zeros(1), N),
            static=np.broadcast_to(np.float32(1), (N, 1)),
        )
    ),
    "samples of sets.0..data": lambda: _synthesize(
        _node_set(
            data=np.broadcast_to(np.float32(1), (2**25, 1, 2**25)),
            t0=broadcast(np.zeros(1), 2**25),
            static=np.broadcast_to(np.float32(1), (2**25, 1)),
        )
    ),
    "slots": lambda: _synthesize(_node_set(slots=broadcast(np.zeros(1, INT), N))),
    "the number of points": lambda: _greens.corners(
        **POINTS, points=broadcast(np.array([[5e3, 0.0, 1e4]]), N), method="linear"
    ),
    "values": lambda: _greens.stf_weights(
        "rate", 0.01, values=broadcast(ONE, N), sampling_rate=100.0
    ),
    "frequencies": lambda: _spectrum(frequencies=broadcast(ONE, N)),
    "coefficients": lambda: _spectrum(coefficients=broadcast(ONE, N)),
}


@pytest.mark.parametrize("what", CONSISTENT)
def test_consistent_huge_views_are_refused(what):
    with pytest.raises(ValueError, match=rf"{what}: must be at most \d+, got"):
        CONSISTENT[what]()


def test_reversed_views():
    """Arrays read backwards (negative strides) are copied in order."""
    d = np.array([1e4, 2e4, 3e4])
    call, points = CALLS["greens.wholespace"][0], dict(POINTS)
    want = call(**{**points, "distances": d})
    got = call(**{**points, "distances": d[::-1].copy()[::-1]})
    np.testing.assert_array_equal(got["data"], want["data"])
    assert _synthesize()["data"].shape[:2] == (1, 3)
    assert _spectrum()["spectrum"].tolist() == [1.0]


@pytest.mark.parametrize("call", CALLS)
def test_the_arguments_are_valid(call):
    """Each call with its own small arguments gets past the checks of the
    lengths (so the tests above refuse the one changed)."""
    function, arguments = CALLS[call]
    if call == "greens.synthesize":
        with pytest.raises(ValueError, match="missing node"):  # (no sets)
            function(**arguments)
    else:
        function(**arguments)
