"""The seis._seis.waveform bindings."""

from __future__ import annotations

import numpy as np
import pytest
import seis._seis.waveform as rs
from obspy.signal.interpolation import lanczos_interpolation


@pytest.mark.parametrize("step", [1.0, 1.25, 2.0, 10 / 3, 7.77])
def test_lanczos_resample_is_obspys(step):
    """ObsPy's ``lanczos_interpolation`` with ``a=20``, also at the ends of
    the trace, where its kernel reaches outside the samples."""
    x = np.random.default_rng(3).standard_normal(1000)
    n = int((len(x) - 1) / step) + 1
    want = lanczos_interpolation(x, 0.0, 1.0, 0.0, step, n, a=20)
    for data in (x, np.repeat(x, 2)[::2]):  # (contiguous, strided)
        got = rs.lanczos_resample(data, step, n)
        assert got.flags.owndata is False and got.base is not None
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    # 31 samples at 100 Hz hold 25 at 80 Hz: the last falls on the trace's
    # end but for rounding, where ObsPy's function raises
    with pytest.raises(ValueError):
        lanczos_interpolation(x[:31], 0.0, 1 / 100, 0.0, 1 / 80, 25, a=20)
    short = rs.lanczos_resample(x[:31], (1 / 80) / (1 / 100), 25)
    np.testing.assert_allclose(short[-1], x[30], rtol=0, atol=1e-10)
    for bad in ((x, 0.5, 2), (x, np.nan, 2), (x, step, len(x) + 1), (x, step, -1)):
        with pytest.raises(ValueError):
            rs.lanczos_resample(*bad)
