"""The binding ``seis._seis.catalog``: views, keywords, odd input."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from catalog_helpers import sample
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from seis._seis import catalog as _catalog
from shared import run_with_threads

CALLS = {
    "b_value": (1.0,),
    "b_positive": (),
    "completeness_magnitude": ("maximum_curvature",),
}


@pytest.mark.parametrize("name", CALLS)
def test_magnitudes_are_read_without_a_copy(name):
    magnitudes = sample(np.random.default_rng(1), 100)
    before = magnitudes.copy()
    out = getattr(_catalog, name)(magnitudes, *CALLS[name], _debug_input_addresses=True)
    address = magnitudes.__array_interface__["data"][0]
    assert out.pop("_input_addresses") == {"magnitudes": address}
    np.testing.assert_array_equal(magnitudes, before)
    # Every other value of an array, which are not side by side.
    strided = np.repeat(magnitudes, 2)[::2]
    np.testing.assert_equal(getattr(_catalog, name)(strided, *CALLS[name]), out)


def test_keywords():
    assert _catalog.check_params(magnitude_bin=0.2, min_difference=0.4) is None
    with pytest.raises(TypeError, match="unexpected keyword argument 'mc'"):
        _catalog.check_params(mc=1.0)
    with pytest.raises(ValueError, match=r"^magnitude_bin: expected a number"):
        _catalog.check_params(magnitude_bin="0.1")
    with pytest.raises(ValueError, match=r"^stability_range"):
        _catalog.check_params(stability_range=-1.0)
    with pytest.raises((TypeError, ValueError), match="magnitudes"):
        _catalog.b_value(np.arange(3), 1.0)


@settings(deadline=None)
@given(
    magnitudes=hnp.arrays(
        np.float64,
        st.integers(0, 40),
        elements=st.floats(-2, 9) | st.sampled_from([np.nan, np.inf, -99.0, 1e300]),
    ),
    name=st.sampled_from(list(CALLS)),
    magnitude_bin=st.sampled_from([0.0, 0.01, 0.1, 1.0]) | st.floats(),
)
def test_fuzz_never_crashes(magnitudes, name, magnitude_bin):
    try:
        out = getattr(_catalog, name)(
            magnitudes, *CALLS[name], magnitude_bin=magnitude_bin
        )
    except ValueError:
        return
    if name == "completeness_magnitude":
        assert len({len(v) for v in out.values() if isinstance(v, np.ndarray)}) == 1
        assert out["n_events"][0] == len(magnitudes)
    else:
        assert 0 < out["b_value"] < np.inf
        assert 0 < out["b_value_uncertainty"] < np.inf


SCRIPT = """
import pickle, sys
from catalog_helpers import sample
import numpy as np
from seis import catalog
m = sample(np.random.default_rng(1), 50_000)
out = [
    catalog.b_value_arrays(m, 1.0),
    catalog.b_positive_arrays(m),
    catalog.completeness_magnitude_arrays(m, "b_value_stability"),
]
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    run_with_threads(SCRIPT, threads=("1", "4", None), path=[Path(__file__).parent])
