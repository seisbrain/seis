"""`seis.source.isola.io`: ISOLA's files, written and read back, and the
layouts of the files ISOLA writes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from seis.source.isola import io

# The layouts below follow the files ISOLA-BaBoo 2024 writes (its Event20
# example); the numbers are made up.
INV1 = (
    " All trial positions and shifts for subevent#           1\n"
    " (isour = source position,ishift*dt=time shift)\n"
    " isour,ishift,corr,moment,DC%,str,dip,rak,str,dip,rak\n"
    "     1     -3    0.414265       0.2169E+17     1.738"
    "    294     85    -27     26     62   -175\n"
    "     2      0    0.834610       0.8960E+17    18.308"
    "    256     39    -53     31     59   -116\n"
    "\n"
    " trailing text\n"
)
INV3 = (
    "     2     0              -101.9206e+15              9.3523e+15"
    "            -13.9903e+15              8.8538e+15            -48.4449e+15"
    "             16.3638e+15\n"
)
CORR = (
    " \n"
    " 2D correlation for isub=           1\n"
    "     1   -2.1000    0.3960       303.   82.  -42.        40.   48. -169."
    "    1.05   98.40  0.32665E-06  0.19119E+17\n"
    "     1   -1.8000    0.4036       300.   82.  -38.        36.   53. -170."
    "    1.18   98.37  0.32431E-06  0.19990E+17\n"
)


def test_allstat(tmp_path):
    table = pd.DataFrame(
        {
            "station": ["AAA", "BBB"],
            "use": [True, False],
            "weight_n": [1.0, 0.0],
            "weight_e": [1.0, 0.5],
            "weight_z": [2.0, 1.0],
            "f1": [0.02, 0.03],
            "f2": [0.03, 0.04],
            "f3": [0.08, 0.09],
            "f4": [0.1, 0.11],
        }
    )
    path = tmp_path / "allstat.dat"
    io.write_allstat(path, table)
    got = io.read_allstat(path)
    pd.testing.assert_frame_equal(got, table)
    assert tuple(got.columns) == io.ALLSTAT_COLUMNS
    path.write_text("AAA 1 1 1 1 0.1 0.2\n")
    with pytest.raises(ValueError, match="AAA"):
        io.read_allstat(path)
    path.write_text("AAA\n")
    with pytest.raises(ValueError, match="8 numbers"):
        io.read_allstat(path)


def test_inpinv(tmp_path):
    want = dict(
        mode="deviatoric",
        dt=0.3,
        n_sources=5,
        shift_first=-7,
        shift_step=1,
        shift_last=7,
        n_subevents=1,
        band=(0.03, 0.04, 0.05, 0.06),
        data_variance=1.5e-11,
    )
    path = tmp_path / "inpinv.dat"
    io.write_inpinv(path, **want)
    assert io.read_inpinv(path) == want
    assert len(path.read_text().splitlines()) == 16
    with pytest.raises(ValueError, match="mode"):
        io.write_inpinv(path, **(want | dict(mode="best")))
    lines = path.read_text().splitlines()
    lines[1] = "7"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="unknown inversion mode 7"):
        io.read_inpinv(path)
    path.write_text("\n".join(lines[:10]))
    with pytest.raises(ValueError, match="10 lines"):
        io.read_inpinv(path)


def test_raw(tmp_path):
    data = np.random.default_rng(0).standard_normal((3, 50)) * 1e-6
    path = tmp_path / "AAAraw.dat"
    io.write_raw(path, data, 0.25)
    got = io.read_raw(path)
    assert list(got.columns) == ["time", "n", "e", "z"]
    np.testing.assert_allclose(got["time"], np.arange(50) * 0.25)
    np.testing.assert_allclose(got[["n", "e", "z"]].to_numpy().T, data, rtol=1e-6)
    with pytest.raises(ValueError, match="shape"):
        io.write_raw(path, data[:2], 0.25)
    path.write_text("0.0 1.0 2.0\n")
    with pytest.raises(ValueError, match="raw record"):
        io.read_raw(path)


def test_elemse_round_trip_and_basis(tmp_path):
    """Elements to ISOLA's six basis tensors and back, in float32; one
    basis seismogram read as the elements it stands for."""
    rng = np.random.default_rng(1)
    g = rng.standard_normal((2, 3, 6, 40))
    path = tmp_path / "elemse01.dat"
    io.write_elemse(path, g, 0.5)
    np.testing.assert_allclose(io.read_elemse(path, 2), g, rtol=1e-5, atol=1e-6)
    raw = np.fromfile(path, "<f4").reshape(2, 6, 40, 4)
    np.testing.assert_allclose(raw[0, 0, :, 0], np.arange(40) * 0.5)
    # Basis 1 alone (Kikuchi & Kanamori's M_xy) is -M_tp: G_tp = -e1.
    only = np.zeros_like(raw)
    only[0, 0, :, 1:] = 1.0
    only.tofile(path)
    got = io.read_elemse(path, 2)
    np.testing.assert_array_equal(got[0, :, 5], -1.0)
    np.testing.assert_array_equal(got[0, :, :5], 0.0)
    with pytest.raises(ValueError, match="3 stations"):
        io.read_elemse(path, 3)
    with pytest.raises(ValueError, match="0 stations"):
        io.read_elemse(path, 0)
    with pytest.raises(ValueError, match="shape"):
        io.write_elemse(path, g[:, :, :5], 0.5)


def test_crustal(tmp_path):
    model = pd.DataFrame(
        {
            "top": [0.0, 2000.0, 30000.0],
            "vp": [5000.0, 6000.0, 8000.0],
            "vs": [2900.0, 3500.0, 4600.0],
            "density": [2500.0, 2800.0, 3300.0],
            "qp": [300.0, 600.0, 1000.0],
            "qs": [150.0, 300.0, 500.0],
        }
    )
    path = tmp_path / "crustal.dat"
    io.write_crustal(path, model, title="test model")
    pd.testing.assert_frame_equal(io.read_crustal(path), model)
    assert path.read_text().startswith("test model\n")
    lines = path.read_text().splitlines()
    lines[2] = "    9"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="announces 9 layers and has 4"):
        io.read_crustal(path)
    path.write_text("x\n")
    with pytest.raises(ValueError, match="too short"):
        io.read_crustal(path)


def test_results(tmp_path):
    p = tmp_path / "inv1.dat"
    p.write_text(INV1)
    inv1 = io.read_inv1(p)
    assert tuple(inv1.columns) == io.INV1_COLUMNS and len(inv1) == 2
    assert inv1["point"].tolist() == [1, 2] and inv1["shift"].tolist() == [-3, 0]
    assert inv1["scalar_moment"][1] == 0.896e17 and inv1["rake_2"][1] == -116.0
    p.write_text("nothing\n")
    with pytest.raises(ValueError, match="no table"):
        io.read_inv1(p)
    p = tmp_path / "inv3.dat"
    p.write_text(INV3)
    inv3 = io.read_inv3(p)
    assert inv3["point"].tolist() == [2] and inv3["m_rr"][0] == -101.9206e15
    assert inv3["m_tp"][0] == 16.3638e15
    p = tmp_path / "corr01.dat"
    p.write_text(CORR)
    corr = io.read_corr(p)
    assert tuple(corr.columns) == io.CORR_COLUMNS and len(corr) == 2
    assert corr["time_shift"].tolist() == [-2.1, -1.8]
    assert corr["iso"][0] == 98.4 and corr["scalar_moment"][1] == 0.1999e17
