"""The seis._seis.waveform bindings."""

from __future__ import annotations

import numpy as np
import pytest
import seis._seis.waveform as rs
from obspy.signal.interpolation import lanczos_interpolation


@pytest.mark.parametrize("step", [1.0, 1.25, 2.0, 10 / 3, 7.77])
def test_lanczos_at_another_rate(step):
    """ObsPy's ``lanczos_interpolation`` with ``a=20``, also at the ends of
    the trace, where its kernel reaches outside the samples."""
    x = np.random.default_rng(3).standard_normal(1000)
    places = np.arange(int((len(x) - 1) / step) + 1) * step
    want = lanczos_interpolation(x, 0.0, 1.0, 0.0, step, len(places), a=20)
    for data in (x, np.repeat(x, 2)[::2]):  # (contiguous, strided)
        got = rs.lanczos_at(data, places)
        assert got.flags.owndata is False and got.base is not None
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    # 31 samples at 100 Hz hold 25 at 80 Hz: the last falls on the trace's
    # end but for rounding, where ObsPy's function raises
    with pytest.raises(ValueError):
        lanczos_interpolation(x[:31], 0.0, 1 / 100, 0.0, 1 / 80, 25, a=20)
    last = rs.lanczos_at(x[:31], np.array([24 * ((1 / 80) / (1 / 100))]))
    np.testing.assert_allclose(last, x[30], rtol=0, atol=1e-10)


def test_lanczos_at_any_places():
    """As ObsPy's function gives each of them alone."""
    x = np.random.default_rng(4).standard_normal(300)
    places = np.array([0.0, 299.0, 7.3, 7.3, 150.5, 291.99, 0.01])
    want = [lanczos_interpolation(x, 0.0, 1.0, p, 1.0, 1, a=20)[0] for p in places]
    for data in (x, np.repeat(x, 2)[::2]):
        np.testing.assert_allclose(rs.lanczos_at(data, places), want, atol=1e-12)
    for bad in (-0.1, 299.1, np.nan):
        with pytest.raises(ValueError, match="does not lie within a trace of 300"):
            rs.lanczos_at(x, np.array([bad]))
