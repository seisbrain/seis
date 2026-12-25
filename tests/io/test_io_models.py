"""
The programs' velocity model files read as velocity models
(seis.io._models) and the resolver programs call
(:func:`seis.io.as_velocity_model`).
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from io_helpers import model_1d, model_3d, needs_hdf5
from seis._seis import hypoinverse as _hyp
from shared import assert_same_grids, assert_same_layers, layers_dataset, written

import seis.io as sio
from seis import Spool
from seis.core import grid as G
from seis.core import velocity
from seis.exceptions import FormatError
from seis.io import _netcdf
from seis.locate.hypodd import io as hio
from seis.locate.hypoinverse import io as hpf
from seis.locate.nonlinloc import io as nio

VENDOR_CRH = (
    Path(__file__).parents[2] / "vendor" / "hypoinverse" / "testone" / "gey.crh"
)

#: A CRH file and its velocities and tops.
CRH = "socal\n 5.00 0.00\n 6.00 4.00\n 6.60 15.0\n"
S_CRH = "socal S\n 2.90 0.00\n 3.50 5.00\n"


def _crt() -> str:
    """A small valid CRT travel-time table."""
    dd1, nd1, dd2, nd2, dz1, nz1, dz2, nz2 = 1000.0, 4, 2000.0, 2, 1000.0, 3, 2000.0, 2
    nd, nz = 1 + nd1 + nd2, 1 + nz1 + nz2
    table = _hyp.CrustModel.table(
        "TABLE",
        0.000125,  # s/m
        np.array([0.0, 30000.0]),
        np.array([5000.0, 6000.0]),
        (dd1, nd1, dd2, nd2, dz1, nz1, dz2, nz2),
        np.arange(nz, dtype=np.int64),
        np.zeros((nz, nd), dtype=np.int64),
    )
    return written(hpf.write_crt, table)


def _layer_text(gradient: float = 0.0, last: float = 0.0) -> str:
    return written(
        nio.write_control,
        [
            ("CONTROL", {"message_flag": 1, "random_seed": 5}),
            (
                "LAYER",
                dict(zip(_LAYER, [0.0, 5.0, 0.0, 2.9, 0.0, 2.7, 0.0], strict=True)),
            ),
            (
                "LAYER",
                dict(
                    zip(_LAYER, [4.0, 6.0, gradient, 3.5, 0.0, 2.7, 0.0], strict=True)
                ),
            ),
            (
                "LAYER",
                dict(zip(_LAYER, [15.0, 6.6, last, 3.8, 0.0, 2.7, 0.1], strict=True)),
            ),
        ],
    )


_LAYER = ("depth", "vp", "vp_grad", "vs", "vs_grad", "density", "density_grad")


# ------------------------------------------------------------- Hypoinverse


def test_crh_with_a_vp_vs_ratio(tmp_path):
    (tmp_path / "p.crh").write_text(CRH)
    got = sio.read_velocity_model(tmp_path / "p.crh", vp_vs_ratio=1.75)
    want = velocity.layered_model(
        [0.0, 4000.0, 15000.0],
        [5000.0, 6000.0, 6600.0],
        np.array([5000.0, 6000.0, 6600.0]) / 1.75,
    )
    assert_same_layers(got, want)
    # the same by content alone (no extension), from bytes and text
    assert sio.detect_format(CRH.encode(), "velocity_model") == "hypoinverse.crh"
    assert_same_layers(sio.read_velocity_model(CRH.encode(), vp_vs_ratio=1.75), got)
    assert_same_layers(sio.read_velocity_model(text=CRH, vp_vs_ratio=1.75), got)


def test_crh_round_trips_the_hypoinverse_model():
    """The model's P layers are the CRH file's (as Hypoinverse reads it)."""
    crust = hpf.read_crh(VENDOR_CRH)
    model = sio.read_velocity_model(VENDOR_CRH, vp_vs_ratio=1.78)
    params = crust.parameters()
    np.testing.assert_array_equal(model["depth"], params["top"])
    np.testing.assert_array_equal(model["vp"], params["velocity"])
    np.testing.assert_array_equal(model["vs"], params["velocity"] / 1.78)
    from seis.locate.hypoinverse._catalog import crust_model

    again = crust_model(model, "P").parameters()
    for key in ("top", "velocity"):
        np.testing.assert_array_equal(again[key], params[key])


def test_crh_with_an_s_file(tmp_path):
    """Two CRH files: the layers split at the tops of both, no velocity
    changed."""
    (tmp_path / "p.crh").write_text(CRH)
    (tmp_path / "s.crh").write_text(S_CRH)
    got = sio.read_velocity_model(tmp_path / "p.crh", s_source=tmp_path / "s.crh")
    want = velocity.layered_model(
        [0.0, 4000.0, 5000.0, 15000.0],
        [5000.0, 6000.0, 6000.0, 6600.0],
        [2900.0, 2900.0, 3500.0, 3500.0],
    )
    assert_same_layers(got, want)
    # the S file as bytes or a file object
    got = sio.read_velocity_model(CRH.encode(), s_source=io.BytesIO(S_CRH.encode()))
    assert_same_layers(got, want)


def test_crh_errors(tmp_path):
    (tmp_path / "p.crh").write_text(CRH)
    with pytest.raises(ValueError, match=r"one wave; give vp_vs_ratio .* second CRH"):
        sio.read_velocity_model(tmp_path / "p.crh")
    with pytest.raises(ValueError, match="not both"):
        sio.read_velocity_model(
            tmp_path / "p.crh", vp_vs_ratio=1.7, s_source=CRH.encode()
        )
    with pytest.raises(ValueError, match="not a CRH file"):
        sio.read_velocity_model(tmp_path / "p.crh", s_source=b"x\n 0.00 0.00\n")
    with pytest.raises(ValueError, match="not a CRH file"):
        sio.read_velocity_model(
            text="x\nfast slow\n", file_format="hypoinverse.crh", vp_vs_ratio=2
        )
    # a ratio that makes Vs at least Vp
    with pytest.raises(ValueError, match="smaller than vp"):
        sio.read_velocity_model(tmp_path / "p.crh", vp_vs_ratio=0.9)
    with pytest.raises(TypeError, match=r"hypoinverse\.crh, which takes no gradient"):
        sio.read_velocity_model(tmp_path / "p.crh", gradient_step=1.0)


def test_crt_is_refused(tmp_path):
    text = _crt()
    (tmp_path / "t.crt").write_text(text)
    assert sio.detect_format(text.encode(), "velocity_model") == "hypoinverse.crt"
    for source in (tmp_path / "t.crt", text.encode()):
        with pytest.raises(ValueError, match="travel-time table, not a velocity"):
            sio.read_velocity_model(source)


def test_crt_detected_from_a_prefix():
    """A table longer than the detection prefix ends early there, and is
    still a CRT table; other content cut there is not."""
    text = _crt()
    head, body = text.split("\n", 1)
    long = head + "\n" + body * 4000  # (repeats past the 64 KiB prefix)
    assert len(long) > 64 << 10
    assert sio.detect_format(long.encode(), "velocity_model") == "hypoinverse.crt"
    with pytest.raises(FormatError):
        sio.detect_format(b"x" * (70 << 10), "velocity_model")
    with pytest.raises(FormatError):
        sio.detect_format(b"x\n" + b"y" * (70 << 10), "velocity_model")


# --------------------------------------------------------------- GrowClust


def test_vzmodel_points_become_layers():
    text = "0.0 5.0 2.9\n4.0 6.0 0.0\n4.0 6.5 3.7\n20.0 7.0 4.0\n"
    got = sio.read_velocity_model(
        text=text,
        file_format="growclust.vzmodel",
        vp_vs_ratio=1.8,
        gradient_step=8000.0,
    )
    want = velocity.layered_model_from_profile(
        [0.0, 4000.0, 4000.0, 20000.0],
        [5000.0, 6000.0, 6500.0, 7000.0],
        [2900.0, 6000.0 / 1.8, 3700.0, 4000.0],
        gradient_step=8000.0,
    )
    assert_same_layers(got, want)
    assert want["depth"].tolist() == [0.0, 4000.0, 12000.0, 20000.0]


@pytest.mark.parametrize(
    ("file_format", "text"),
    [
        ("growclust.vzmodel", "0 5 2.9\n4 6 3.5\n"),
        ("hash.velocity", "0 5\n4 6\n"),
        ("nonlinloc.layer", "LAYER 0 5 0.1 2.9 0 2.7 0\nLAYER 4 6 0 3.5 0 2.7 0\n"),
        ("taup.nd", "0 5 2.9 2.7\n4 6 3.5 2.7\n"),
        ("taup.tvel", "a\nb\n0 5 2.9 2.7\n4 6 3.5 2.7\n"),
    ],
)
def test_gradients_need_a_step(tmp_path, file_format, text):
    """One rule and one message for every file whose velocities are linear
    between points; a program says it of a file too."""
    kw = {"vp_vs_ratio": 1.75} if file_format == "hash.velocity" else {}
    match = "add gradient_step=250.0, .* to the call of seis.io.read_velocity_model"
    with pytest.raises(ValueError, match=match):
        sio.read_velocity_model(text=text, file_format=file_format, **kw)
    kw["gradient_step"] = 1000.0
    got = sio.read_velocity_model(text=text, file_format=file_format, **kw)
    assert got["depth"].tolist() == [0.0, 1000.0, 2000.0, 3000.0, 4000.0]
    path = tmp_path / f"model{'.nd' if file_format == 'taup.nd' else ''}"
    path.write_text(text)
    if file_format in ("nonlinloc.layer", "taup.nd"):  # (told by a path alone)
        with pytest.raises(ValueError, match=match):
            sio.as_velocity_model(path, program="X")


def test_profile_layers():
    """The shared layering of piecewise-linear profiles."""
    got = velocity.layered_model_from_profile(
        [0.0, 2000.0, 2000.0, 3000.0],
        [5000.0, 6000.0, 6500.0, 6500.0],
        [3000.0, 3000.0, 3700.0, 3700.0],
        gradient_step=1000.0,
    )
    want = [5250.0, 5750.0, 6500.0], [3000.0, 3000.0, 3700.0]
    assert_same_layers(got, velocity.layered_model([0.0, 1000.0, 2000.0], *want))
    with pytest.raises(ValueError, match="positive"):
        velocity.layered_model_from_profile([0.0], [5.0], [3.0], gradient_step=0)
    with pytest.raises(ValueError, match="equally long"):
        velocity.layered_model_from_profile([0.0], [5.0], [], gradient_step=1)
    with pytest.raises(ValueError, match="point 2 of the profile must be finite"):
        velocity.layered_model_from_profile([0.0, 1.0], [5.0, 3.0], [3.0, 3.0])
    with pytest.raises(ValueError, match="must not decrease"):
        velocity.layered_model_from_profile(
            [1.0, 0.0], [5.0, 6.0], [3.0, 3.0], gradient_step=1
        )


# --------------------------------------------------------------- NonLinLoc


def test_layer_statements(tmp_path):
    path = tmp_path / "nlloc.in"
    path.write_text(_layer_text())
    assert sio.detect_format(path, "velocity_model") == "nonlinloc.layer"
    got = sio.read_velocity_model(path)
    want = velocity.layered_model(
        [0.0, 4000.0, 15000.0], [5000.0, 6000.0, 6600.0], [2900.0, 3500.0, 3800.0]
    )
    assert_same_layers(got, want)
    # a file of LAYER lines alone, with a comment
    lines = "# model\n" + "\n".join(
        line for line in _layer_text().splitlines() if line.startswith("LAYER")
    )
    assert_same_layers(sio.read_velocity_model(text=lines), want)


def test_layer_gradients():
    text = _layer_text(gradient=0.1)
    got = sio.read_velocity_model(text=text, gradient_step=4000.0)
    # 4-15 km at 6.0 + 0.1 km/s per km (0.1 m/s per m): three layers of
    # 11/3 km at their middles
    thick = 11000.0 / 3.0
    want = velocity.layered_model(
        [0.0, 4000.0, 4000.0 + thick, 4000.0 + 2 * thick, 15000.0],
        [5000.0, *(6000.0 + 0.1 * thick * (k + 0.5) for k in range(3)), 6600.0],
        [2900.0, 3500.0, 3500.0, 3500.0, 3800.0],
    )
    pd.testing.assert_frame_equal(got, want, rtol=1e-15, atol=0)
    with pytest.raises(ValueError, match="half-space"):
        sio.read_velocity_model(text=_layer_text(last=0.1), gradient_step=1000.0)


def test_layer_errors():
    with pytest.raises(ValueError, match="no NonLinLoc LAYER model"):
        sio.read_velocity_model(text="LAYER 0 5\n", file_format="nonlinloc.layer")
    with pytest.raises(ValueError, match="no LAYER statements"):
        sio.read_velocity_model(text="CONTROL 1 5\n", file_format="nonlinloc.layer")
    for top in (0, 4):  # (at one depth, the first would be no layer)
        with pytest.raises(ValueError, match="tops of its LAYERs must strictly"):
            sio.read_velocity_model(
                text=f"LAYER 4 5 0 2.9 0 2.7 0\nLAYER {top} 6 0 3.5 0 2.7 0\n"
            )
    # statements that change the model beyond its layers are not dropped
    for other in ("SPHERE 5 0 0 2 7 4 2.7", "INCLUDE more.in"):
        text = f"LAYER 0 5 0 3 0 2.7 0\n{other}\n"
        with pytest.raises(ValueError, match="1D model of its LAYERs would drop"):
            sio.read_velocity_model(text=text, file_format="nonlinloc.layer")
        with pytest.raises(FormatError):
            sio.read_velocity_model(text=text)


def test_layer_detection_past_the_prefix():
    """A control file whose LAYERs come after long comments is detected; text
    that is not a control file is not read whole."""
    text = "# model comment\n" * 4600 + "LAYER 0 5 0 3 0 2.7 0\n"
    got = sio.read_velocity_model(text=text)
    assert_same_layers(got, velocity.layered_model([0.0], [5000.0], [3000.0]))
    with pytest.raises(FormatError):
        sio.read_velocity_model(text="x y\n" * 20000 + "LAYER 0 5 0 3 0 2.7 0\n")
    with pytest.raises(FormatError):
        sio.read_velocity_model(text="# comment\n" * 5000)


def test_grid_header_is_not_a_growclust_model():
    with pytest.raises(FormatError):
        sio.read_velocity_model(text="2 6 3 0 0 0 1 1 1 VELOCITY FLOAT\n")


def _write_model_grids(folder: Path, model: Spool, p_type: str = "SLOW_LEN"):
    p, s = (grid.update(grid.data.astype("float32")) for grid in model)
    vp, (spacing, *_) = p.data, G.geometry(p)[1]
    # (grids hold SI values: the writer converts them to the km/s, s/km,
    # ... of NonLinLoc's types)
    values = {
        "SLOW_LEN": np.float32(spacing) / vp,
        "VELOCITY": vp,
        "VELOCITY_METERS": vp,
        "SLOWNESS": 1 / vp,
        "VEL2": vp * vp,
        "SLOW2": 1 / (vp * vp),
        "SLOW2_METERS": 1 / (vp * vp),
    }[p_type]
    units = {
        "SLOW_LEN": "s",
        "SLOWNESS": "s/m",
        "VEL2": "m²/s²",
        "SLOW2": "s²/m²",
        "SLOW2_METERS": "s²/m²",
    }.get(p_type, "m/s")
    p = p.update(values).update_attrs(grid_type=p_type, data_units=units)
    sio.write_grid(p, folder / "m.P.mod", "nonlinloc.grid")
    sio.write_grid(s, folder / "m.S.mod", "nonlinloc.grid")


@pytest.mark.parametrize(
    "p_type",
    [
        "SLOW_LEN",
        "VELOCITY",
        "VELOCITY_METERS",
        "SLOWNESS",
        "VEL2",
        "SLOW2",
        "SLOW2_METERS",
    ],
)
def test_model_grids(tmp_path, p_type):
    model = velocity.layered_to_grid(
        model_1d(),
        [0.0, 1000.0, 2000.0],
        [0.0, 1000.0],
        [0.0, 1000.0, 2000.0, 3000.0],
        "SIMPLE 35.0 -117.0 0.0",
    )
    _write_model_grids(tmp_path, model, p_type)
    for name in ("m", "m.P.mod", "m.S.mod", "m.P.mod.hdr", "m.S.mod.buf"):
        assert sio.detect_format(tmp_path / name, "velocity_model") == "nonlinloc.model"
        got = sio.read_velocity_model(tmp_path / name)
        for g, m in zip(got, model, strict=True):
            assert g.attrs == m.attrs
            np.testing.assert_allclose(g.data, m.data, rtol=1e-6)
    # the grid files themselves are grids
    assert sio.detect_format(tmp_path / "m.P.mod.hdr") == "nonlinloc.grid"
    # resolved for a program, the values are read, not mapped from the files
    got = sio.as_velocity_model(tmp_path / "m", program="X")
    for values in (grid.data for grid in got):
        assert not values.flags.writeable  # (seis objects are immutable)
        while values is not None:
            assert not isinstance(values, np.memmap)
            values = values.base if isinstance(values, np.ndarray) else None


def test_model_grids_errors(tmp_path):
    model = model_3d()
    with pytest.raises(ValueError, match="needs a path"):
        sio.read_velocity_model(b"x", file_format="nonlinloc.model")
    (tmp_path / "x.csv").write_text("depth,vp,vs\n0,5000,3000\n")
    with pytest.raises(ValueError, match="no NonLinLoc P model grid"):
        sio.read_velocity_model(tmp_path / "x.csv", file_format="nonlinloc.model")
    # a P grid alone is a P-only model
    vp, vs = model
    small = vp.update(vp.data.astype("float32"))
    sio.write_grid(small, tmp_path / "p.P.mod", "nonlinloc.grid")
    got = sio.read_velocity_model(tmp_path / "p")
    assert [grid.attrs["quantity"] for grid in got] == ["vp"]
    # not a model grid type
    length = vp.update_attrs(grid_type="LENGTH", data_units="m")
    sio.write_grid(length, tmp_path / "t.P.mod", "nonlinloc.grid")
    assert not _sniff(tmp_path / "t")
    with pytest.raises(ValueError, match="not a velocity model grid"):
        sio.read_velocity_model(tmp_path / "t", file_format="nonlinloc.model")
    # a header that does not parse
    (tmp_path / "h.P.mod.hdr").write_text("nonsense\n")
    assert not _sniff(tmp_path / "h")
    # SLOW_LEN with unequal spacings
    slow = vp.update(1 / vp.data).update_attrs(grid_type="SLOW_LEN")
    sio.write_grid(slow, tmp_path / "u.P.mod", "nonlinloc.grid")
    with pytest.raises(ValueError, match="equal spacings"):
        sio.read_velocity_model(tmp_path / "u")
    # S on other nodes
    sio.write_grid(vp, tmp_path / "d.P.mod", "nonlinloc.grid")
    cut = vs.select(x=(0, 1), samples=True)
    sio.write_grid(cut, tmp_path / "d.S.mod", "nonlinloc.grid")
    with pytest.raises(ValueError, match="differ in nodes"):
        sio.read_velocity_model(tmp_path / "d")
    # no projection
    frameless = vp.update_attrs(projection=None, nll_transform=None)
    sio.write_grid(frameless, tmp_path / "n.P.mod", "nonlinloc.grid")
    with pytest.raises(ValueError, match="needs a projection"):
        sio.read_velocity_model(tmp_path / "n")


def _sniff(path: Path) -> bool:
    from seis.io import _models
    from seis.io._api import _source

    return _models._sniff_model(_source(path, None), "velocity_model")


@needs_hdf5
def test_labels_count_where_the_stated_spacing_is_another(tmp_path):
    """A file of every second node of a grid, whose attr still states the
    spacing of all of them."""
    grid = G.make_grid(
        np.ones((3, 4), dtype=np.float32),
        origin=(0.0, 0.0),
        grid_spacing=(2.0, 2.0),
        grid_type="TIME2D",
        station="S",
        phase="P",
        source=(0.0, 0.0, 0.0),
    )
    patches, attrs = _netcdf._named(grid, "grid")
    [(name, patch)] = patches.items()
    stated = {name: patch.update_attrs(spacing=(1.0, 1.0))}
    _netcdf.write_netcdf(stated, tmp_path / "g.nc", attrs=attrs)
    [back] = sio.read_grid(tmp_path / "g.nc")
    assert G.geometry(back)[1] == (2.0, 2.0)


def test_a_time_grid_is_not_a_model(tmp_path):
    time = G.make_grid(
        np.ones((3, 4), dtype=np.float32),
        origin=(0.0, 0.0),
        grid_spacing=(1000.0, 1000.0),
        grid_type="TIME2D",
        station="XX_A_",
        source=(0.0, 0.0, 0.0),
    )
    sio.write_grid(time, tmp_path / "t.P.mod", "nonlinloc.grid")
    assert not _sniff(tmp_path / "t")
    with pytest.raises(ValueError, match="TIME2D grid, not a velocity model"):
        sio.read_velocity_model(tmp_path / "t", file_format="nonlinloc.model")


# ------------------------------------------------------------------ HypoDD


def test_hypodd_inp(tmp_path):
    path = tmp_path / "hypoDD.inp"
    hio.write_hypodd_inp(
        {"events": "event.dat"},
        velocity.layered_model([-1000.0, 3000.0], [5000.0, 6000.0], [3000.0, 3500.0]),
        path,
        data="ct",
    )
    with pytest.raises(FormatError, match=r"hypodd\.inp"):
        sio.read_velocity_model(path)
    got = sio.read_velocity_model(path, file_format="hypodd.inp")
    inp = hio.read_hypodd_inp(path)
    want = inp["velocity_model"].assign(depth=[0.0, 3000.0])
    assert_same_layers(got, want)
    with pytest.raises(ValueError, match=r"not a hypoDD\.inp file"):
        sio.read_velocity_model(text="x\n", file_format="hypodd.inp")
    hio.write_hypodd_inp(
        {"events": "event.dat"},
        velocity.layered_model(
            [-5000.0, -1000.0, 3000.0],
            [5000.0, 5500.0, 6000.0],
            [3000.0, 3200.0, 3500.0],
        ),
        path,
        data="ct",
    )
    with pytest.raises(ValueError, match="layer top other than the first"):
        sio.read_velocity_model(path, file_format="hypodd.inp")


# ---------------------------------------------------------------- detection


def test_detection_lists_the_candidates():
    """Content more than one parser takes is ambiguous: FormatError names
    them, and file_format decides."""
    # a CRH file whose lines are also HASH's points
    text = "1 2\n 5.00 0.00\n 6.00 4.00\n"
    with pytest.raises(FormatError, match=r"hypoinverse\.crh.*hash\.velocity"):
        sio.read_velocity_model(text=text)
    got = sio.read_velocity_model(
        text=text, file_format="hypoinverse.crh", vp_vs_ratio=2.0
    )
    assert list(got["depth"].values) == [0.0, 4000.0]
    with pytest.raises(FormatError, match="no format of velocity_model"):
        sio.read_velocity_model(b"\x00\x01")
    # (paths without a name are no NonLinLoc grid or model root)
    for path in (Path("."), Path("/")):
        with pytest.raises(FormatError, match="no format of velocity_model"):
            sio.read_velocity_model(path)
        with pytest.raises(FormatError, match="no format recognized"):
            sio.detect_format(path)


def test_formats_table_lists_the_model_formats():
    names = set(sio.formats("velocity_model")["name"])
    assert {
        "hypoinverse.crh",
        "hypoinverse.crt",
        "growclust.vzmodel",
        "nonlinloc.layer",
        "nonlinloc.model",
        "hypodd.inp",
    } <= names


# ----------------------------------------------------------------- resolver


def test_a_model_passes_untouched():
    for model in (model_1d(), model_3d()):
        assert sio.as_velocity_model(model, program="X") is model
    assert sio.as_velocity_model(model_1d(), program="X", only_1d="y") is not None
    with pytest.raises(ValueError, match="X supports 1D velocity models only; y"):
        sio.as_velocity_model(model_3d(), program="X", only_1d="y")
    other = object()
    assert sio.as_velocity_model(other, program="X") is other
    assert sio.as_velocity_model(None, program="X") is None


def test_a_path_is_read_and_checked(tmp_path):
    sio.write_velocity_model(model_1d(), tmp_path / "m.csv")
    got = sio.as_velocity_model(str(tmp_path / "m.csv"), program="X")
    assert_same_layers(got, sio.read_velocity_model(tmp_path / "m.csv"))
    (tmp_path / "p.crh").write_text(CRH)
    got = sio.as_velocity_model(tmp_path / "p.crh", program="X", vp_vs_ratio=1.75)
    assert len(got) == 3
    with pytest.raises(ValueError, match=r"own S velocities \(vs\)"):
        sio.as_velocity_model(tmp_path / "m.csv", program="X", vp_vs_ratio=1.7)
    with pytest.raises(ValueError, match="one wave"):
        sio.as_velocity_model(tmp_path / "p.crh", program="X")
    with pytest.raises(FileNotFoundError):
        sio.as_velocity_model(tmp_path / "missing.csv", program="X")


@needs_hdf5
def test_3d_models(tmp_path):
    """A 3D model is read and its file closed; a 1D-only program refuses it."""
    model = model_3d()
    sio.write_velocity_model(model, tmp_path / "m.nc")
    got = sio.as_velocity_model(tmp_path / "m.nc", program="X")
    assert_same_grids(got, model)
    (tmp_path / "m.nc").unlink()  # (closed: removable on every platform)
    assert got[0].data.sum() > 0
    sio.write_velocity_model(model, tmp_path / "m.nc")
    message = "HASH supports 1D velocity models only; do this"
    with pytest.raises(ValueError, match=message):
        sio.as_velocity_model(tmp_path / "m.nc", program="HASH", only_1d="do this")
    (tmp_path / "m.nc").unlink()
    sio.write_grid(model[0], tmp_path / "g.P.mod", "nonlinloc.grid")
    with pytest.raises(ValueError, match=message):
        sio.as_velocity_model(tmp_path / "g", program="HASH", only_1d="do this")
    # an old 1D NetCDF model for a 1D-only program
    layers_dataset(model_1d()).to_netcdf(tmp_path / "one.nc", engine="scipy")
    got = sio.as_velocity_model(tmp_path / "one.nc", program="HASH", only_1d="x")
    assert_same_layers(got, model_1d())


# ------------------------------------------------------------------ fuzzing


_NUMBER = st.one_of(st.floats(-10, 10), st.just(float("nan")))
_LINES = st.lists(
    st.one_of(
        st.text(max_size=40),
        st.tuples(*[_NUMBER] * 3).map(lambda v: " ".join(f"{x:5.2f}" for x in v)),
        st.tuples(*[_NUMBER] * 7).map(lambda v: "LAYER " + " ".join(map(str, v))),
    ),
    max_size=8,
).map("\n".join)


@settings(max_examples=200, deadline=None)
@given(
    text=_LINES,
    fmt=st.sampled_from(
        [None, "hypoinverse.crh", "growclust.vzmodel", "nonlinloc.layer", "hypodd.inp"]
    ),
    options=st.sampled_from(
        [
            {},
            {"vp_vs_ratio": 1.75},
            {"s_source": b"x\n 3.00 0.00\n"},
            {"gradient_step": 0.5},
        ]
    ),
)
def test_model_readers_take_any_text(text, fmt, options):
    """Random lines, numbers and LAYER statements through every new reader:
    ValueError (FormatError included), TypeError for an option the format
    does not take, or a checked 1D model; never a crash."""
    try:
        got = sio.read_velocity_model(text=text, file_format=fmt, **options)
    except (ValueError, TypeError):
        return
    assert_same_layers(velocity.check_layered_model(got), got)
