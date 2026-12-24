"""`seis.source.decompose_moment_tensor`: fractions, scalar moment, nodal
planes and axes of known tensors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from seis import source
from seis.source import double_couple_tensor


def plane_misfits(row, strike, dip, rake) -> list[float]:
    """The largest difference between the unit double couple of (strike,
    dip, rake) and that of each plane of ``row``."""
    want = double_couple_tensor(strike, dip, rake, 1.0)
    return [
        float(
            np.abs(
                double_couple_tensor(
                    row[f"strike_{k}"], row[f"dip_{k}"], row[f"rake_{k}"], 1.0
                )
                - want
            ).max()
        )
        for k in ("1", "2")
    ]


@pytest.mark.parametrize(
    "mechanism",
    [(0.0, 90.0, 0.0), (30.0, 60.0, 90.0), (217.0, 35.0, -64.0), (300.0, 12.0, 170.0)],
)
def test_double_couples(mechanism):
    m0 = 3.2e16
    row = source.decompose_moment_tensor(double_couple_tensor(*mechanism, m0)).iloc[0]
    assert row["scalar_moment"] == pytest.approx(m0, rel=1e-12)
    assert row["moment_magnitude"] == pytest.approx((np.log10(m0) - 9.1) / 1.5)
    assert row["double_couple"] == pytest.approx(1.0, abs=1e-12)
    assert abs(row["iso"]) < 1e-12 and abs(row["clvd"]) < 1e-12
    # each plane alone gives the mechanism's double couple, and the two
    # planes are different planes (their normals perpendicular)
    assert max(plane_misfits(row, *mechanism)) < 1e-9

    def normal(k):
        s, d = np.radians(row[f"strike_{k}"]), np.radians(row[f"dip_{k}"])
        return np.array([-np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), -np.cos(d)])

    assert abs(normal("1") @ normal("2")) < 1e-9
    assert row["t_length"] == pytest.approx(m0) and row["p_length"] == pytest.approx(
        -m0
    )
    assert abs(row["n_length"]) < 1e-9 * m0
    for k in ("t", "p", "n"):
        assert 0.0 <= row[f"{k}_plunge"] <= 90.0
        assert 0.0 <= row[f"{k}_azimuth"] < 360.0


def test_strike_slip_axes():
    """Left-lateral on a vertical fault striking north (M_NE = -m_tp > 0):
    T at N45E (or S45W), P at N135E, both horizontal."""
    row = source.decompose_moment_tensor([0, 0, 0, 0, 0, -1e15]).iloc[0]
    assert row["p_plunge"] == pytest.approx(0, abs=1e-9)
    assert row["t_azimuth"] % 180 == pytest.approx(45.0)
    assert row["p_azimuth"] % 180 == pytest.approx(135.0)
    assert row["n_plunge"] == pytest.approx(90.0)


def test_a_table_is_read_by_the_names_of_its_columns():
    m = np.random.default_rng(0).normal(size=(3, 6))
    names = ["m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp"]
    table, want = pd.DataFrame(m, columns=names), source.decompose_moment_tensor(m)
    for given in (table, table[names[::-1]], table.assign(event_id="a")):
        got = source.decompose_moment_tensor(given)
        pd.testing.assert_frame_equal(got, want)
    missing = table.astype("Float64")
    missing.loc[1, "m_rt"] = pd.NA
    got = source.decompose_moment_tensor(missing)
    assert got["scalar_moment"].isna().tolist() == [False, True, False]
    with pytest.raises(ValueError, match=r"tensor table is missing columns \['m_tp'\]"):
        source.decompose_moment_tensor(table.drop(columns="m_tp"))


@pytest.mark.parametrize(
    ("tensor", "iso", "clvd"),
    [
        ([1.0, 1.0, 1.0, 0, 0, 0], 1.0, 0.0),
        ([-2.0, -2.0, -2.0, 0, 0, 0], -1.0, 0.0),
        ([2.0, -1.0, -1.0, 0, 0, 0], 0.0, 1.0),
        ([-2.0, 1.0, 1.0, 0, 0, 0], 0.0, -1.0),
        # Isotropic 1 plus a deviatoric part of largest magnitude 2:
        # c_iso = 1/3, and the rest a CLVD.
        ([3.0, 0.0, 0.0, 0, 0, 0], 1 / 3, 2 / 3),
        # Of opposite signs: over the sum of the parts (Vavryčuk, 2015, eq. 10).
        # Over the largest eigenvalue of the tensor, c_iso would be 1/2.
        ([-1.0, 2.0, 2.0, 0, 0, 0], 1 / 3, -2 / 3),
    ],
)
def test_fractions(tensor, iso, clvd):
    row = source.decompose_moment_tensor(1e14 * np.array(tensor)).iloc[0]
    assert row["iso"] == pytest.approx(iso, abs=1e-12)
    assert row["clvd"] == pytest.approx(clvd, abs=1e-12)
    assert abs(row["iso"]) + abs(row["clvd"]) + row["double_couple"] == pytest.approx(1)


def test_shapes_and_bad_tensors():
    rng = np.random.default_rng(2)
    m = rng.standard_normal((2, 3, 6)) * 1e15
    out = source.decompose_moment_tensor(m)
    assert isinstance(out, pd.DataFrame) and len(out) == 6
    one = source.decompose_moment_tensor(m[1, 2])
    pd.testing.assert_series_equal(
        out.iloc[5], one.iloc[0], check_names=False, check_exact=True
    )
    bad = source.decompose_moment_tensor([[0.0] * 6, [np.nan, 1, 1, 1, 1, 1]])
    assert bad.isna().all().all()
    for shape in ((5,), (2, 7), ()):
        with pytest.raises(ValueError, match="last dimension of 6"):
            source.decompose_moment_tensor(np.ones(shape))


def test_double_couple_tensor():
    """Left-lateral slip on a vertical fault striking north is m_tp = -M0
    (conventions.qmd). Angles of a small NumPy type give the same
    double-precision tensor (no float16 overflow)."""
    np.testing.assert_allclose(
        double_couple_tensor(0.0, 90.0, 0.0, 2e15), [0, 0, 0, 0, 0, -2e15], atol=1.0
    )
    want = double_couple_tensor(30.0, 60.0, 90.0, 1e15)
    got = double_couple_tensor(*np.array([30, 60, 90], dtype=np.int8), 1e15)
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, want)
