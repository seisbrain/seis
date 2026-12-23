"""The Store: blocks, index, selection, concat, check and immutability."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from greens_helpers import MEDIUM, small_store

import seis
import seis.io as sio
from seis import greens


def _block(**kw):
    args = {
        "data": np.zeros((2, 1, 3, 2, 4)),
        "source_depths": [1000.0, 2000.0],
        "receiver_depths": [0.0],
        "distances": [0.0, 100.0, 200.0],
        "components": ["ZEX", "REX"],
        "dt": 0.1,
        "t0": np.zeros((2, 1, 3)),
        "static": np.zeros((2, 1, 3, 2)),
        "max_frequency": 2.0,
        "lead": 0.0,
    }
    args.update(kw)
    return greens.layered_block(**args)


def _store(*blocks, **kw):
    return greens.Store(list(blocks), engine="test", **kw)


def block_3d(station="XX.A.", coords=None, **attrs):
    shape = (3, 2, 2, 2, 3, 5)
    return seis.Patch(
        np.zeros(shape, dtype=np.float32),
        coords={
            "receiver_component": ["E", "N", "Z"],
            "source_component": ["Fx", "Fz"],
            "source_z": [-2000.0, -1000.0],
            "source_y": [0.0, 500.0],
            "source_x": [0.0, 500.0, 1000.0],
            "time": np.arange(5) * 0.1,
            "t0": (("source_z", "source_y", "source_x"), np.zeros((2, 2, 3))),
            "static": (greens.DIMS_3D[:-1], np.zeros(shape[:-1], dtype=np.float32)),
        }
        | (coords or {}),
        dims=greens.DIMS_3D,
        attrs={
            "geometry": "3d",
            "lead": 0.0,
            "max_frequency": 2.0,
            "quantity": "displacement",
            "source": "step",
            "station": station,
            "receiver_x": 0.0,
            "receiver_y": 0.0,
            "receiver_z": 0.0,
            **attrs,
        },
    )


def changed(block, data=None, dims=None, drop=(), attrs=None, **coords):
    """A block with other parts."""
    kept = {n: (block.coords.dim_map[n], c) for n, c in block.coords.items()}
    kept = {n: c for n, c in (kept | coords).items() if n not in drop}
    data = block.data if data is None else data
    attrs = dict(block.attrs) if attrs is None else attrs
    return seis.Patch(data, kept, dims or block.dims, attrs)


def test_layered_block_layout():
    b = _block()
    assert b.dims == greens.LAYERED_DIMS
    assert b.dtype == np.float32
    assert not b.data.flags.writeable
    assert b.attrs == {
        "geometry": "layered",
        "lead": 0.0,
        "max_frequency": 2.0,
        "quantity": "displacement",
        "source": "step",
    }
    np.testing.assert_allclose(b.get_array("time"), [0.0, 0.1, 0.2, 0.3])
    assert b.get_coord("time").step == 0.1


@pytest.mark.parametrize(
    "change, message",
    [
        ({"data": np.zeros((2, 3, 2, 4))}, "5 dims"),
        ({"dt": 0.0}, "dt: must be finite and positive"),
        ({"distances": [0.0, 200.0, 100.0]}, "increase strictly"),
        ({"distances": [-1.0, 100.0, 200.0]}, "negative"),
        ({"components": ["ZEX", "ZEX"]}, "repeat"),
        ({"components": ["ZEX", "XYZ"]}, "unknown names"),
        ({"max_frequency": 6.0}, "max_frequency"),
        ({"lead": -0.1}, "lead must be"),
        ({"lead": np.nan}, "lead must be"),
        ({"data": np.zeros((2, 1, 3, 2, 0)), "t0": np.zeros((2, 1, 3))}, "empty"),
    ],
)
def test_bad_blocks(change, message):
    with pytest.raises(ValueError, match=message):
        _block(**change)


def test_block_structure_problems():
    b = _block()
    with pytest.raises(ValueError, match=r"must be a seis\.Patch, got ndarray"):
        _store(b.data)
    with pytest.raises(ValueError, match="geometry"):
        _store(b.update_attrs(geometry="flat"))
    with pytest.raises(ValueError, match="dims"):
        _store(b.transpose(*b.dims[::-1]))
    with pytest.raises(ValueError, match="no t0"):
        _store(changed(b, drop=["t0"]))
    with pytest.raises(ValueError, match="static must have dims"):
        _store(changed(b, static=(greens.LAYERED_DIMS[:3], np.zeros((2, 1, 3)))))
    with pytest.raises(ValueError, match="no quantity"):
        _store(changed(b, attrs={k: v for k, v in b.attrs.items() if k != "quantity"}))
    with pytest.raises(ValueError, match="quantity must be"):
        _store(b.update_attrs(quantity="velocity"))
    with pytest.raises(ValueError, match="source must be"):
        _store(b.update_attrs(source="impulse"))
    with pytest.raises(ValueError, match="time is the lag"):
        _store(changed(b, time=("time", b.get_array("time") + 1)))
    with pytest.raises(ValueError, match="evenly"):
        _store(changed(b, time=("time", [0.0, 0.1, 0.3, 0.4])))
    with pytest.raises(ValueError, match="engine"):
        greens.Store([b], engine="")
    # float64 values are stored as float32.
    s = _store(b.update(data=b.data.astype(np.float64)))
    assert s[0].dtype == np.float32


def test_3d_blocks_are_validated():
    s = _store(block_3d(), block_3d("XX.B."), projection="utm:11N")
    greens.check(s)
    assert list(s.index["station"]) == ["XX.A.", "XX.B."]
    assert s.index["source_x_step"].iloc[0] == 500.0
    assert np.isnan(s.index["distance_min"].iloc[0])
    with pytest.raises(ValueError, match="station"):
        _store(block_3d(""))
    with pytest.raises(ValueError, match="receiver_x"):
        _store(block_3d(receiver_x=float("nan")))
    bad = block_3d(coords={"receiver_component": ["E", "N", "X"]})
    with pytest.raises(ValueError, match="receiver_component"):
        _store(bad)
    bad = block_3d(coords={"source_component": ["Fx", "Mzx"]})
    with pytest.raises(ValueError, match="source_component"):
        _store(bad)
    with pytest.raises(ValueError, match="projection"):
        greens.check(_store(block_3d()))
    with pytest.raises(ValueError, match="3D stores are not implemented"):
        greens.seismograms_arrays(
            s,
            source_depth=0.0,
            receiver_depth=0.0,
            distance=0.0,
            azimuth=0.0,
            moment_tensor=[1.0] * 6,
        )


def test_store_is_immutable():
    s = small_store()
    with pytest.raises(AttributeError):
        s.foo = 1
    with pytest.raises(AttributeError):
        del s._index
    index, model = s.index, s.model
    index.loc[0, "geometry"] = "x"
    model.loc[0, "vp"] = 1.0
    assert s.index.loc[0, "geometry"] == "layered"
    assert s.model.loc[0, "vp"] == MEDIUM["vp"]
    with pytest.raises(TypeError):
        s.manifest["engine"] = "x"
    with pytest.raises(ValueError):
        s[0].data[0, 0, 0, 0, 0] = 1.0
    assert "wholespace" in repr(s)


def test_index_and_manifest():
    s = small_store()
    row = s.index.iloc[0]
    assert row["source_depth_min"] == 3000.0
    assert row["distance_step"] == 2000.0
    assert row["time_step"] == 0.02
    assert row["components"].startswith("ZSS,RSS")
    assert row["shape"][:4] == (2, 1, 3, 15)
    assert s.manifest["conventions"] == greens.CONVENTIONS
    assert s.manifest["engine"] == "wholespace"
    assert list(s.model.columns) == list(greens.MODEL_COLUMNS)
    assert len(s.store_id) == 32


def test_store_id_is_stable():
    # The digest of the index, model and parameters, fixed for a fixed
    # store: a change here means stored ids change too.
    a = small_store(distances=[0.0, 1000.0], components=["ZEX", "REX"])
    b = small_store(distances=[0.0, 1000.0], components=["ZEX", "REX"])
    assert a.store_id == b.store_id == "2f9399360862ec08092423bd4149236d"
    c = small_store(distances=[0.0, 1000.0], components=["ZEX"])
    assert c.store_id != a.store_id


def test_model_table():
    b = _block()
    model = pd.DataFrame(
        {
            "top": [0.0, 1000.0],
            "vp": [5000.0, 6000.0],
            "vs": [2900.0, 3500.0],
            "density": [2600.0, 2700.0],
            "qp": [200.0, 400.0],
            "qs": [100.0, 200.0],
        }
    )
    s = _store(b, model=model)
    pd.testing.assert_frame_equal(s.model, model)
    with pytest.raises(ValueError, match="no column qs"):
        _store(b, model=model.drop(columns="qs"))
    with pytest.raises(ValueError, match="NaN"):
        _store(b, model=model.assign(qp=np.nan))
    with pytest.raises(ValueError, match="top must increase"):
        _store(b, model=model.assign(top=[1.0, 0.0]))
    for other in ([1, 2], xr.Dataset.from_dataframe(model.set_index("top"))):
        with pytest.raises(TypeError, match=r"DataFrame of layers .*layered_model"):
            _store(b, model=other)
    assert _store(b).model.empty


def test_parameters():
    b = _block()
    s = _store(b, parameters='{"a": 1}')
    assert s.manifest["parameters"] == '{"a": 1}'
    with pytest.raises(TypeError, match="mapping"):
        _store(b, parameters=[1])
    with pytest.raises(ValueError, match="JSON"):
        _store(b, parameters={"a": object()})


def test_select_ranges_and_boxes():
    s = small_store(distances=np.arange(0.0, 4001.0, 1000.0))
    assert len(s.select()) == 1
    sub = s.select(distance=(500.0, 2500.0), source_depth=(None, 3000.0))
    (block,) = sub
    np.testing.assert_array_equal(block.get_array("distance"), [1000.0, 2000.0])
    np.testing.assert_array_equal(block.get_array("source_depth"), [3000.0])
    assert sub.index.iloc[0]["distance_min"] == 1000.0
    assert sub.store_id != s.store_id
    assert len(s.select(distance=(5000.0, 6000.0))) == 0
    assert len(s.select(distance=(np.nan, np.nan))) == 1
    assert len(s.select(distance=None)) == 1
    boxes = s.select(
        distance=np.array([[0.0, 1000.0], [3000.0, 4000.0], [9000.0, 9500.0]]),
        source_depth=(3000.0, 4000.0),
    )
    assert len(boxes) == 2
    assert [b.get_array("distance").tolist() for b in boxes] == [
        [0.0, 1000.0],
        [3000.0, 4000.0],
    ]
    # The range overlaps the block but holds none of its nodes.
    assert len(s.select(distance=(1100.0, 1200.0))) == 0
    with pytest.raises(ValueError, match="one row count"):
        s.select(distance=np.zeros((2, 2)), source_depth=np.zeros((3, 2)))
    with pytest.raises(ValueError, match="starts after"):
        s.select(distance=(2.0, 1.0))
    with pytest.raises(ValueError, match=r"\(n, 2\)"):
        s.select(distance=(1.0, 2.0, 3.0))
    with pytest.raises(TypeError, match="unknown name"):
        s.select(depth=(0, 1))
    with pytest.raises(TypeError, match="time cannot"):
        s.select(time=(0, 1))


def test_a_grid_keeps_the_numbers_it_was_given(tmp_path):
    """Also where they are no whole metres, and evenly spaced but for their
    last digit."""
    distances, depths = [0.0, 0.1, 0.2, 0.3], np.arange(5, 9) * 333.3
    s = small_store(distances=distances, source_depths=depths, components=["ZEX"])
    # (as before the blocks were patches)
    assert s.store_id == "07300c760325ce4e0ff26cf3b2ab4c89"
    stores = [s]
    if importlib.util.find_spec("zarr"):
        sio.write_greens(s, tmp_path / "s.zarr")
        stores.append(sio.read_greens(tmp_path / "s.zarr"))
    for store in stores:
        assert store[0].get_array("distance").tolist() == distances
        assert store[0].get_array("source_depth").tolist() == depths.tolist()
        for d in distances:
            [block] = store.select(distance=(d, d))
            assert block.get_array("distance").tolist() == [d]
            assert store[0].select(distance=(d, d)).shape[2] == 1
        assert len(store.select(source_depth=np.column_stack([depths, depths]))) == 4
        some = store.select(distance=(None, 0.2))
        assert some[0].get_array("distance").tolist() == distances[:3]
        assert some[0].get_array("source_depth").tolist() == depths.tolist()
        assert len(some.select(distance=(0.2, 0.2))) == 1
    assert s[0] == stores[-1][0] == seis.Patch.from_xarray(s.to_xarray())
    # an axis that a start and a step give to the bit has a step
    assert small_store()[0].get_coord("distance").step == 2000.0


def test_select_attributes():
    a = small_store(sampling_rate=50.0, lead=0.1)
    b = small_store(sampling_rate=20.0, lead=0.1)
    s = greens.concat([a, b])
    assert len(s.select(lead=0.1)) == 2
    assert len(s.select(max_frequency=2.0)) == 1
    assert len(s.select(max_frequency=[2.0, 5.0])) == 2
    assert len(s.select(geometry="lay*")) == 2
    assert len(s.select(geometry="3d")) == 0
    assert len(s.select(components="ZSS,*")) == 2


def test_concat():
    a = small_store(distances=[0.0, 1000.0])
    b = small_store(distances=[2000.0, 3000.0])
    s = greens.concat([a, b])
    assert len(s) == 2
    assert s.manifest["engine"] == "wholespace"
    assert s.manifest["parameters"].startswith('{"stores"')
    c = greens.concat([a])
    assert c.store_id == a.store_id
    other = small_store(vp=6100.0)
    with pytest.raises(ValueError, match="models"):
        greens.concat([a, other])
    x = _store(_block(lead=a.index["lead"].iloc[0]), model=a.model)
    mixed = greens.concat([a, x])
    assert mixed.manifest["engine"] == "wholespace+test"
    # Stores of different leads would misalign arrivals between them.
    with pytest.raises(ValueError, match=r"different leads .* lead=0\.04\)"):
        greens.concat([a, _store(_block(), model=a.model)])
    with pytest.raises(ValueError, match="projection"):
        greens.concat([x, _store(_block(), model=a.model, projection="utm:11N")])
    with pytest.raises(ValueError, match="at least one"):
        greens.concat([])
    with pytest.raises(TypeError, match="Stores"):
        greens.concat([a, 1])


def test_concat_of_engine_versions():
    """Versions of one engine may sample differently, so they do not mix."""
    a = small_store(distances=[0.0, 1000.0])

    def of_version(version, engine="wholespace"):
        block = _block(lead=a.index["lead"].iloc[0])
        return greens.Store(
            [block], model=a.model, engine=engine, engine_version=version
        )

    for old in ("", "1"):
        with pytest.raises(
            ValueError, match=f"versions of wholespace .*'2' and '{old}'"
        ):
            greens.concat([a, of_version(old)])
    assert len(greens.concat([a, of_version("2")])) == 2
    # Versions of different engines have nothing to do with each other.
    assert len(greens.concat([a, of_version("1", engine="test")])) == 2


def test_to_xarray():
    a = small_store(distances=[0.0, 1000.0], duration=1.0)
    b = small_store(distances=[2000.0, 3000.0], duration=1.0)
    da = greens.concat([a, b]).to_xarray()
    assert da.sizes["distance"] == 4
    assert da.dtype == np.float32
    assert da.attrs["geometry"] == "layered"
    assert seis.Patch.from_xarray(a.to_xarray()) == a[0]
    with pytest.raises(ValueError, match="empty"):
        a.select(distance=(9e9, 9e9)).to_xarray()
    c = small_store(distances=[0.0, 1000.0], duration=2.0)
    with pytest.raises(ValueError, match="uniform"):
        greens.concat([a, c]).to_xarray()
    holes = greens.concat(
        [a, small_store(distances=[2000.0], source_depths=[3000.0], duration=1.0)]
    )
    with pytest.raises(ValueError, match="tile"):
        holes.to_xarray()
    with pytest.raises(ValueError, match="tile"):
        greens.concat([a, a]).to_xarray()


def test_check_finds_problems():
    s = small_store()
    greens.check(s)
    with pytest.raises(TypeError):
        greens.check(1)
    b = s[0]
    bad = b.update(data=np.where(b.data == 0, np.float32(np.nan), b.data))
    with pytest.raises(ValueError, match="values must be finite"):
        greens.check(greens.Store([bad], engine="x"))
    nan_t0 = changed(b, t0=(b.dims[:3], b.get_array("t0") * np.nan))
    with pytest.raises(ValueError, match="t0 must be finite"):
        greens.check(greens.Store([nan_t0], engine="x"))
    parts = (s._handles, s._index, dict(s.manifest), s._model)
    wrong = greens.Store._from_parts(
        parts[0], parts[1].assign(distance_max=1.0), *parts[2:]
    )
    with pytest.raises(ValueError, match="index does not describe"):
        greens.check(wrong)
    for key, value, message in [
        ("conventions", "x", "conventions"),
        ("engine", "", "no engine"),
        ("parameters", "[1]", "parameters"),
        ("store_id", "0" * 32, "store_id does not match"),
    ]:
        manifest = {**s.manifest, key: value}
        bad_store = greens.Store._from_parts(parts[0], parts[1], manifest, parts[3])
        with pytest.raises(ValueError, match=message):
            greens.check(bad_store)
    unstructured = greens.Store._from_parts(
        [b.transpose(*b.dims[::-1])], parts[1], parts[2], parts[3]
    )
    with pytest.raises(ValueError, match="dims"):
        greens.check(unstructured)
    wide = greens.Store._from_parts(
        [b.update(data=b.data.astype(np.float64))], parts[1], parts[2], parts[3]
    )
    with pytest.raises(ValueError, match="float32"):
        greens.check(wide)
    empty = s.select(distance=(9e9, 9e9))
    greens.check(empty)
