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
            **_qseis_model(kw), components=["ZDD"], dt=0.1, n=64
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


def broadcast(values: np.ndarray, n: int, reverse: bool) -> np.ndarray:
    """``values`` with its first value (or row) repeated ``n`` times in
    place: ``n`` rows that take no memory, with strides of 0."""
    view = np.broadcast_to(values[:1], (n, *values.shape[1:]))
    return view[::-1] if reverse else view


def refused(call: str, name: str, n: int, reverse: bool) -> None:
    function, arguments = CALLS[call]
    function(**{**arguments, name: broadcast(arguments[name], n, reverse)})


@pytest.mark.parametrize(("call", "name"), ARGUMENTS)
@given(n=huge, reverse=st.booleans())
@settings(max_examples=10, deadline=1000)
def test_huge_views_are_refused(call, name, n, reverse):
    """``ValueError`` naming the argument (or its group), whatever the length
    and the sign of the strides, without reading the rows (a deadline) or
    copying them (half a terabyte at the least: the process would abort)."""
    group = {"top": "|depth", "corner_set": "|pair arrays"}.get(name, "")
    group = "|pairs|pair arrays" if name.startswith("pair_") else group
    with pytest.raises(ValueError, match=name + group):
        refused(call, name, n, reverse)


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
