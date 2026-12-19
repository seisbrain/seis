"""`seis.source.isola.io`: ISOLA's files, written and read back, and the
layouts of the files ISOLA writes."""

from __future__ import annotations

import contextlib
import io as pyio

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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
    io.write_allstat(table, path)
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
        mode=2,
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
    io.write_inpinv(want, path)
    assert io.read_inpinv(path) == want
    assert io.MODES[want["mode"]] == "deviatoric"
    assert len(path.read_text().splitlines()) == 16
    with pytest.raises(ValueError, match="mode"):
        io.write_inpinv(want | dict(mode="deviatoric"), path)
    with pytest.raises(ValueError, match="needs band, data_variance"):
        io.write_inpinv({k: want[k] for k in list(want)[:7]}, path)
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
    io.write_raw(data, path, dt=0.25)
    got = io.read_raw(path)
    assert list(got.columns) == ["time", "n", "e", "z"]
    np.testing.assert_allclose(got["time"], np.arange(50) * 0.25)
    np.testing.assert_allclose(got[["n", "e", "z"]].to_numpy().T, data, rtol=1e-6)
    with pytest.raises(ValueError, match="shape"):
        io.write_raw(data[:2], path, dt=0.25)
    path.write_text("0.0 1.0 2.0\n")
    with pytest.raises(ValueError, match="raw record"):
        io.read_raw(path)


def test_elemse_round_trip_and_basis(tmp_path):
    """Elements to ISOLA's six basis tensors and back, in float32; the file
    as written; one basis seismogram read as the elements it stands for;
    a path, bytes or a binary file object."""
    rng = np.random.default_rng(1)
    g = rng.standard_normal((2, 3, 6, 40))
    path = tmp_path / "elemse01.dat"
    io.write_elemse(g, path, dt=0.5)
    got = io.read_elemse_inputs(path, n_stations=2)
    np.testing.assert_allclose(got, g, rtol=1e-5, atol=1e-6)
    out = pyio.BytesIO()
    io.write_elemse(g, out, dt=0.5)
    assert out.getvalue() == path.read_bytes()
    for source in (str(path), path.read_bytes(), pyio.BytesIO(path.read_bytes())):
        np.testing.assert_array_equal(io.read_elemse_inputs(source, n_stations=2), got)
    raw = io.read_elemse(path, n_stations=2)
    assert raw.shape == (2, 6, 40, 4)
    np.testing.assert_array_equal(
        raw, np.fromfile(path, "<f4").reshape(2, 6, 40, 4).astype(np.float64)
    )
    np.testing.assert_allclose(raw[0, 0, :, 0], np.arange(40) * 0.5)
    # Basis 1 alone (Kikuchi & Kanamori's M_xy) is -M_tp: G_tp = -e1.
    only = np.zeros_like(raw, dtype="<f4")
    only[0, 0, :, 1:] = 1.0
    only.tofile(path)
    got = io.read_elemse_inputs(path, n_stations=2)
    np.testing.assert_array_equal(got[0, :, 5], -1.0)
    np.testing.assert_array_equal(got[0, :, :5], 0.0)
    with pytest.raises(ValueError, match="3 stations"):
        io.read_elemse(path, n_stations=3)
    with pytest.raises(ValueError, match="0 stations"):
        io.read_elemse(path, n_stations=0)
    with pytest.raises(ValueError, match="3 bytes"):
        io.read_elemse(b"abc", n_stations=1)
    with pytest.raises(ValueError, match="shape"):
        io.write_elemse(g[:, :, :5], path, dt=0.5)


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
    io.write_crustal(model, path, title="test model")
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
    lines[2] = "  1e999"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="integers"):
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
    p.write_text(INV3.replace("     2     0", "   2.5     0"))
    with pytest.raises(ValueError, match="column point must hold integers"):
        io.read_inv3(p)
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


READERS = [
    io.read_allstat,
    io.read_inpinv,
    io.read_raw,
    lambda p: io.read_elemse_inputs(p, n_stations=2),
    io.read_crustal,
    io.read_inv1,
    io.read_inv3,
    io.read_corr,
]
#: Lines of the files above, which random edits turn into near misses.
PIECES = [*INV1.splitlines(), *INV3.splitlines(), *CORR.splitlines()]


@settings(max_examples=200, deadline=None)
@given(
    st.lists(
        st.one_of(
            st.sampled_from(PIECES),
            st.text(alphabet="0123456789.-+eE, \tabcd*\x1a", max_size=40),
        ),
        max_size=20,
    ),
    st.binary(max_size=64),
)
def test_readers_never_crash(tmp_path_factory, lines, raw):
    """Random text and bytes give a table or a ValueError."""
    path = tmp_path_factory.mktemp("fuzz") / "file.dat"
    for content in ("\n".join(lines).encode("latin-1"), raw):
        path.write_bytes(content)
        for read in READERS:
            with contextlib.suppress(ValueError):
                read(path)


#: The run files of `seis.test.reference.isola` for the inputs of the test
#: below. ISOLA reads words, not columns, and skips the comment lines.
REFERENCE_FILES = {
    "allstat": b"S00 1 1 0.5 0    0.0200    0.0200    0.0800    0.0800\n"
    b"S01 1 1 1 1    0.0300    0.0300    0.1000    0.1000\n",
    "inpinv": b"comment\n2\ncomment\n0.3\ncomment\n5\ncomment\ncomment\n-7 2 9\n"
    b"comment\n1\ncomment\ncomment\n0.02 0.02 0.08 0.08\ncomment\n1.500000e-11\n",
    "raw": b"  0.000000e+00   1.000000e-06  -3.000000e-06   5.000000e-07\n"
    b"  2.500000e-01   2.000000e-06   4.000000e-06   0.000000e+00\n",
    "crustal": b"title\nnumber of layers\n    2\nparameters\ncolumns\n"
    b"    0.000                5.000        2.900         2.500"
    b"          300.0  150.0\n"
    b"    2.000                6.000        3.500         2.700"
    b"          600.0  300.0\n" + b"*" * 73 + b"\n",
}


def test_the_oracle_wrapper_writes_its_own_files():
    """ISOLA's inputs in the reference wrapper, pinned byte for byte, so that
    the oracle does not depend on this module's writers; read back they are
    the inputs, as this module's files are."""
    from seis.test.reference.isola import core as ref

    weights, band = [[1.0, 0.5, 0.0], [1.0] * 3], ([0.02, 0.03], [0.08, 0.1])
    record = np.array([[1e-6, 2e-6], [-3e-6, 4e-6], [5e-7, 0.0]])
    model = pd.DataFrame(
        {
            "top": [0.0, 2000.0],
            "vp": [5000.0, 6000.0],
            "vs": [2900.0, 3500.0],
            "density": [2500.0, 2700.0],
            "qp": [300.0, 600.0],
            "qs": [150.0, 300.0],
        }
    )
    files = {
        "allstat": ref._allstat(["S00", "S01"], weights, *band),
        "inpinv": ref._inpinv(
            "deviatoric", 0.3, 5, (-7, 2, 9), (0.02, 0.02, 0.08, 0.08), 1.5e-11
        ),
        "raw": ref._raw(record, 0.25),
        "crustal": ref._crustal(model),
    }
    assert {k: v.encode() for k, v in files.items()} == REFERENCE_FILES
    table = io.read_allstat(text=files["allstat"])
    assert table["station"].tolist() == ["S00", "S01"] and table["use"].all()
    np.testing.assert_array_equal(
        table[["weight_n", "weight_e", "weight_z"]], np.array(weights)
    )
    np.testing.assert_array_equal(
        table[["f1", "f2", "f3", "f4"]].T, np.repeat(np.array(band), 2, axis=0)
    )
    settings_ = io.read_inpinv(text=files["inpinv"])
    assert settings_ == dict(
        mode=2,
        dt=0.3,
        n_sources=5,
        shift_first=-7,
        shift_step=2,
        shift_last=9,
        n_subevents=1,
        band=(0.02, 0.02, 0.08, 0.08),
        data_variance=1.5e-11,
    )
    raw = io.read_raw(text=files["raw"])
    np.testing.assert_allclose(raw[["n", "e", "z"]].T, record, rtol=1e-12)
    pd.testing.assert_frame_equal(io.read_crustal(text=files["crustal"]), model)
    # One sample per element (Mrr .. Mtp) and component of a station: the
    # basis tensors (x north, y east, z down) M_xy = -M_tp, M_xz = M_rt,
    # -M_yz = M_rp, M_zz - M_xx, M_zz - M_yy and the isotropic one.
    g = np.array([[1.0, 2.0, 4.0, 8.0, 16.0, 32.0]] * 3) * [[1.0], [10.0], [100.0]]
    basis = np.array([-32.0, 8.0, 16.0, -1.0, -3.0, 7.0], dtype="<f4")
    want = np.stack([np.zeros(6, "<f4"), basis, 10 * basis, 100 * basis], axis=1)
    got = ref._elemse(g[None, :, :, None], 0.5)
    assert got == want.tobytes()
    np.testing.assert_allclose(
        io.read_elemse_inputs(got, n_stations=1)[0, ..., 0], g, rtol=1e-6
    )


def test_the_oracle_wrapper_runs_on_its_own_files(monkeypatch):
    """`invert` and `elementary_seismograms` of the reference wrapper never
    call this module's writers."""
    from seis.test.reference.isola import core as ref

    class Ran(Exception):
        """The files in the program's directory."""

    def run(name, *, cwd, **_):
        raise Ran({p.name: p.read_bytes() for p in cwd.iterdir()})

    monkeypatch.setattr(ref, "run_program", run)
    for name in [n for n in vars(io) if n.startswith("write_")]:
        monkeypatch.delattr(io, name)
    data = np.zeros((2, 3, ref.MAX_SAMPLES))
    elementary = np.zeros((1, 2, 3, 6, ref.MAX_SAMPLES))
    kw = dict(dt=0.3, freqmin=[0.02, 0.03], freqmax=[0.08, 0.1])
    weights = np.array([[1.0, 0.5, 0.0], [1.0] * 3])
    with pytest.raises(Ran) as ran:
        ref.invert(data, elementary, weights=weights, **kw)
    files = ran.value.args[0]
    assert files["allstat.dat"] == REFERENCE_FILES["allstat"]
    assert set(files) == {
        *("allstat.dat", "inpinv.dat", "mechan.dat", "elemse01.dat"),
        *("S00raw.dat", "S01raw.dat"),
    }
    for wrong in (weights[:, :2], np.ones((2, 4)), np.ones(3)):
        with pytest.raises(ValueError, match="weights: shape"):
            ref.invert(data, elementary, weights=wrong, **kw)
    model = pd.DataFrame(
        {"top": [0.0], "vp": [5000.0], "vs": [2900.0], "density": [2500.0]}
    ).assign(qp=300.0, qs=150.0)
    with pytest.raises(Ran) as ran:
        ref.elementary_seismograms(model, north=1e4, east=0.0, depth=5e3, dt=0.3)
    assert b"5.000        2.900" in ran.value.args[0]["crustal.dat"]
