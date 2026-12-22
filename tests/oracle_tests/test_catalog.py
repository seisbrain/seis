"""
`seis.catalog` against SeismoStats 1.0.1, which runs in its own environment
(``SEIS_SEISMOSTATS_PYTHON``, ``tests/catalog/catalog_helpers.py``).

The b-values and the numbers of events agree to rounding (1e-12). Three
results differ by design, each by a known amount (the reasons are in
``crates/seis-catalog/PORTING.md``), and agree to rounding once it is taken
off:

* the uncertainty: SeismoStats uses Shi and Bolt's formula for continuous
  magnitudes on binned ones too, which is smaller by ``(u / sinh u)^2``,
  ``u = b ln 10 magnitude_bin / 2``;
* the a-value: SeismoStats counts from the centre of the lowest bin, which
  is ``b magnitude_bin / 2`` larger;
* the mean b-value at the few cutoffs where rounding makes SeismoStats sum
  one cutoff more than it divides by: that one is added to seis's mean.
"""

from __future__ import annotations

import numpy as np
import pytest
from catalog_helpers import LN10, rounded, sample, seismostats
from shared import SEISMOSTATS, requires_reference

from seis import catalog

pytestmark = requires_reference(SEISMOSTATS)


def cases():
    rng = np.random.default_rng(1)
    # Each bin with a completeness magnitude and a smallest difference that
    # are multiples of it, as SeismoStats expects them.
    bins = {0.0: (1.5, 0.3), 0.01: (1.5, 0.05), 0.1: (1.5, 0.3)}
    bins |= {0.2: (1.6, 0.4), 0.5: (1.5, 0.5)}
    for magnitude_bin, (mc, dmc) in bins.items():
        for b in (0.7, 1.0, 1.4):
            for n in (100, 400, 5000):
                magnitudes = sample(rng, n, b, 1.0 - magnitude_bin / 2)
                if n > 100:  # incomplete below 1.5
                    kept = (magnitudes > 1.5) | (rng.random(n) < 0.5)
                    magnitudes = magnitudes[kept]
                yield {
                    "magnitudes": rounded(magnitudes, magnitude_bin),
                    "magnitude_bin": magnitude_bin,
                    "mc": mc if n > 100 else 1.0,
                    "dmc": dmc,
                }


@pytest.fixture(scope="module")
def results():
    both = list(cases())
    return list(zip(both, seismostats(both), strict=True))


def test_b_value(results):
    for case, other in results:
        m, bin_, b = case["magnitudes"], case["magnitude_bin"], other["b"]
        fit = catalog.b_value_arrays(m, case["mc"], magnitude_bin=bin_)
        assert fit["n_events"] == other["n"]
        assert fit["b_value"] == pytest.approx(b, rel=1e-12)
        u = b * LN10 * bin_ / 2
        wider = (np.sinh(u) / u) ** 2 if u else 1.0
        assert fit["b_value_uncertainty"] == pytest.approx(
            other["b_std"] * wider, rel=1e-9
        )
        assert fit["a_value"] == pytest.approx(other["a"] - b * bin_ / 2, abs=1e-9)


def test_b_positive(results):
    for case, other in results:
        m, bin_, b = case["magnitudes"], case["magnitude_bin"], other["plus"]
        keywords = {"magnitude_bin": bin_, "min_difference": case["dmc"]}
        if np.isinf(b):  # all differences in one bin: seis refuses
            with pytest.raises(ValueError, match="equal ones"):
                catalog.b_positive_arrays(m, **keywords)
            continue
        fit = catalog.b_positive_arrays(m, **keywords)
        assert fit["n_differences"] == other["plus_n"]
        assert fit["b_value"] == pytest.approx(b, rel=1e-9)
        u = b * LN10 * bin_ / 2
        wider = (np.sinh(u) / u) ** 2 if u else 1.0
        assert fit["b_value_uncertainty"] == pytest.approx(
            other["plus_std"] * wider, rel=1e-9
        )


def test_completeness_magnitude(results):
    compared = dict.fromkeys((0.01, 0.1, 0.2), 0)
    for case, other in results:
        m, bin_ = case["magnitudes"], case["magnitude_bin"]
        if not bin_:
            continue
        result = catalog.completeness_magnitude_arrays(m, magnitude_bin=bin_)
        assert result["completeness_magnitude"] == pytest.approx(other["maxc"])
        if bin_ not in compared:
            continue
        cutoffs, b, mean = (result[k] for k in ("cutoff", "b_value", "mean_b_value"))
        u = b * LN10 * bin_ / 2
        error = result["b_value_uncertainty"] * (u / np.sinh(u)) ** 2
        rows = np.rint((np.array(other["cutoffs"]) - cutoffs[0]) / bin_).astype(int)
        wanted = int(np.ceil(0.5 / bin_ - 1e-9))
        for row, instability in zip(rows, other["instability"], strict=True):
            taken = len(np.arange(cutoffs[row], cutoffs[row] + 0.5, bin_))
            surplus = b[row + wanted : row + taken].sum() / wanted
            if np.isnan(mean[row] + surplus):
                continue  # (the range has the highest bin, which has no b-value)
            theirs = abs(mean[row] + surplus - b[row]) / error[row]
            assert theirs == pytest.approx(instability, rel=1e-6, abs=1e-9)
            compared[bin_] += 1
    assert compared == {0.01: 2002, 0.1: 190, 0.2: 102}
