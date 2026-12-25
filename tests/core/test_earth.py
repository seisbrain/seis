"""Earth models (``seis.core.earth``)."""

from __future__ import annotations

import copy
import pickle
import re

import numpy as np
import pandas as pd
import pytest
from seis._seis import nonlinloc as _nll

import seis
from seis.core import earth
from seis.core.proj import Projection

FRAME = "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
ROCK = {"vp": 5000.0, "vs": 2900.0, "density": 2700.0, "qp": 600.0, "qs": 300.0}
TWO = {"depth_min": [0.0, 300.0], "vp": [3000.0, 4500.0], "vs": [1700.0, 2600.0]}
HILL = pd.DataFrame({"x": [0, 800, 1200, 1600, 3000], "depth": [0, 0, -90, 0, 0]})
TUNNEL = pd.DataFrame({"x": [1180, 1220, 1220, 1180], "depth": [20, 20, 60, 60]})
BASIN = {"x": [100, 700, 400], "depth": [0, 0, 250]}


def grid(shape=(2, 3, 4), **numbers):
    x, y, depth = (1000.0 * np.arange(n) for n in shape)
    return seis.GridModel(x=x, y=y, depth=depth, projection=FRAME, **numbers)


#: A maker of each class, of any material, with two layers, points and nodes.
MAKERS = {
    "LayeredModel": lambda **m: seis.LayeredModel(depth_min=[0, 4000], **m),
    "GradientModel": lambda **m: seis.GradientModel(depth=[0, 4000], **m),
    "GridModel": lambda **m: grid(**m),
    "Body": lambda **m: seis.Body(**BASIN, **m),
    "SectionModel": lambda **m: seis.SectionModel(
        seis.LayeredModel(depth_min=[0, 300], **m), bodies=[seis.Body(**BASIN, **m)]
    ),
}


@pytest.mark.parametrize("make", MAKERS.values(), ids=MAKERS)
class TestMaterial:
    """One table of numbers, checked in one place for every class."""

    @pytest.mark.parametrize(
        "numbers, message",
        [
            ({"vp": 0}, "vp: must be finite and positive, got 0.0"),
            ({"vp": None}, "vp: must be finite and positive, got nan"),
            ({"vp": np.nan}, "vp: must be finite and positive, got nan"),
            ({"vp": np.inf}, "vp: must be finite and positive, got inf"),
            ({"vp": "fast"}, "vp: must be numbers: Unable to parse string 'fast'"),
            ({"vp": 6.0}, "vp: must be in m/s, got at most 6 (km/s?)"),
            ({"vs": -1}, "vs: must be at least 0 (a fluid) and below vp, got -1.0"),
            ({"vs": 5000}, "vs: must be at least 0 (a fluid) and below vp, got 5000"),
            ({"vs": 1.75}, "vs: must be in m/s, got at most 1.75 (km/s?)"),
            (
                {"vs": np.nan},
                "vs: must be at least 0 (a fluid) and below vp, got nan",
            ),
            ({"density": 0}, "density: must be finite and positive, got 0.0"),
            ({"density": 2.7}, "density: must be in kg/m³, got at most 2.7 (g/cm³?)"),
            ({"qp": 0}, "qp: must be positive, inf for no attenuation, got 0.0"),
            ({"qs": np.nan}, "qs: must be positive, inf for no attenuation, got nan"),
        ],
    )
    def test_what_is_none(self, make, numbers, message):
        with pytest.raises(ValueError) as error:
            make(**(ROCK | numbers))
        assert re.sub(r"^(\w+)\[[0, ]+\]", r"\1", str(error.value)).startswith(message)

    def test_one_number_for_all_and_none_that_is_missing(self, make):
        make(**ROCK)
        make(vp=50, vs=10, density=50)  # (the least that is not in km/s or g/cm³)
        make(vp=5000, vs=0, qs=np.inf)  # a fluid
        with pytest.raises(ValueError, match=r"vp: must be one number.*shape"):
            make(vp=[5000.0, 6000.0, 7000.0])


@pytest.mark.parametrize("make", [MAKERS["LayeredModel"], MAKERS["GradientModel"]])
class TestTables:
    """What the two models of tables share."""

    def test_a_table_and_back(self, make):
        model = make(vp=[5000, 6000], vs=2900, qp=[600, np.inf])
        table = model.to_frame()
        assert list(table)[1:] == ["vp", "vs", "qp"]
        assert (table.dtypes == np.float64).all()
        assert table["vs"].tolist() == [2900.0, 2900.0]
        pd.testing.assert_frame_equal(type(model)(**table).to_frame(), table)
        assert repr(model) == f"{type(model).__name__}:\n{table}"
        table.loc[1, "vp"] = 6100.0
        assert model.at(depth=9e9)["vp"] == 6000.0

    def test_it_never_changes(self, make):
        vp = np.array([5000.0, 6000.0], dtype=np.float32)
        model = make(vp=vp)
        vp[:] = 1.0
        assert model.at(depth=[-1, 9e9])["vp"].tolist() == [5000.0, 6000.0]
        with pytest.raises(AttributeError, match=r"never changes: replace\(\) makes"):
            model.vp = 5
        other = model.replace(vp=[4000, 5000], vs=2000, density=2600)
        assert type(other) is type(model)
        assert other.at(depth=0) == {"vp": 4000.0, "vs": 2000.0, "density": 2600.0}
        assert other.replace(vs=None, density=None).at(depth=0) == {"vp": 4000.0}
        assert model.at(depth=0) == {"vp": 5000.0}
        for same in (copy.deepcopy(other), pickle.loads(pickle.dumps(other))):
            pd.testing.assert_frame_equal(same.to_frame(), other.to_frame())

    def test_missing_numbers(self, make):
        """However pandas and NumPy write that they are missing."""
        for vs in (
            [2900.0, None],
            pd.array([2900.0, None], dtype="Float64"),
            np.ma.array([2900.0, 3500.0], mask=[0, 1]),
        ):
            with pytest.raises(ValueError, match=r"vs\[1\]: .* got nan"):
                make(vp=5000.0, vs=vs)
        with pytest.raises(ValueError, match=r"for each of the 2 .*shape"):
            make(vp=[5000.0, 6000.0, 7000.0])


class TestLayers:
    def test_the_material_at_a_depth(self):
        model = seis.LayeredModel(**TWO)
        assert model.at(depth=300) == {"vp": 4500.0, "vs": 2600.0}
        got = model.at(depth=[[-50, 299.9], [300, 9e9]])
        assert got["vp"].tolist() == [[3000.0, 3000.0], [4500.0, 4500.0]]
        with pytest.raises(ValueError, match=r"depth\[1\]: must be finite, got nan"):
            model.at(depth=[0, np.nan])
        with pytest.raises(TypeError, match="unexpected keyword argument 'x'"):
            model.at(x=0, depth=0)

    @pytest.mark.parametrize(
        "depth, message",
        [
            ([], "depth_min: must be at least one depth"),
            ([0, np.inf], r"depth_min\[1\]: must be finite, got inf"),
            ([0, 0], r"depth_min\[1\]: must be below the top of the layer above"),
            ([[0, 1]], "1-dimensional"),
            (pd.to_datetime(["2020-01-01"]), "depth_min: must be numbers"),
        ],
    )
    def test_its_depths(self, depth, message):
        with pytest.raises(ValueError, match=message):
            seis.LayeredModel(depth_min=depth, vp=5000)

    @pytest.mark.parametrize("spacing", [700.0, 1000.0, 250.0])
    def test_a_grid_is_that_of_vel2grid(self, spacing):
        """Bit for bit, with boundaries off the nodes and on them."""
        vp = np.array([4500.0, 5800.0, 6300.0, 7900.0])
        tops = [0.0, 3300.0, 12700.0, 25000.0]
        model = seis.LayeredModel(depth_min=tops, vp=vp, vs=vp / 1.73, density=2700)
        x = -3000.0 + spacing * np.arange(5)
        y = 1000.0 + spacing * np.arange(3)
        z = -1000.0 + spacing * np.arange(int(30000 / spacing))
        got = model.to_grid(x=x, y=y, depth=z, projection=FRAME)
        # (the top, and the value and gradient of vp, vs and density of each layer)
        zero = np.zeros(4)
        rows = [[z[0], *tops[1:]], vp, zero, vp / 1.73, zero, zero + 2700, zero]
        layers = np.column_stack(rows)
        for name, wave in (("vp", "P"), ("vs", "S")):
            patch = got.patches[name]
            shape, origin = [5, 3, len(z)], [x[0], y[0], z[0]]
            want = _nll.vel2grid(layers, shape, origin, [spacing] * 3, wave=wave)
            # (the seconds that a wave takes across a cell, in km)
            times = (spacing / 1000) / (patch.data / 1000)
            np.testing.assert_array_equal(times, want)
            assert patch.data.flags.c_contiguous
        assert np.all(got.patches["density"].data == 2700)


class TestGradients:
    def test_the_material_at_a_depth(self):
        model = seis.GradientModel(
            depth=[0, 1000, 1000, 2000, 3000],
            vp=[5000, 6000, 7000, 7000, 8000],
            qs=[100, 100, np.inf, np.inf, 200],
        )
        got = model.at(depth=[-9, 500, 1000, 2000, 2500, 3000, 9e9])
        assert got["vp"].tolist() == [5000, 5500, 7000, 7000, 7500, 8000, 8000]
        assert got["qs"].tolist() == [100, 100, np.inf, np.inf, np.inf, 200, 200]

    def test_layers(self):
        """Each has the material at its middle, and equal ones are one."""
        model = seis.GradientModel(
            depth=[0, 1000, 1000, 2000, 3000, 3000],
            vp=[5000, 6000, 7000, 7000, 7000, 8000],
            density=[2600, 2600, 2600, 2600, 2800, 2800],
            qs=[100, np.inf, 300, 300, 300, 300],
        )
        got = model.to_layers(step=500).to_frame()
        want = {
            "depth_min": [0, 500, 1000, 2000, 2500, 3000],
            "vp": [5250, 5750, 7000, 7000, 7000, 8000],
            "density": [2600, 2600, 2600, 2650, 2750, 2800],
            "qs": [np.inf, np.inf, 300, 300, 300, 300],
        }
        pd.testing.assert_frame_equal(got, pd.DataFrame(want, dtype=np.float64))
        # not thicker than the step, and no thinner than that needs
        got = model.to_layers(step=1000 / 3).to_frame()
        assert got["depth_min"].tolist()[:4] == [0, 1000 / 3, 2000 / 3, 1000]
        with pytest.raises(ValueError, match="step: must be given, as the model has"):
            model.to_layers()
        with pytest.raises(ValueError, match="step: must be finite and positive"):
            model.to_layers(step=0)

    def test_no_step_without_gradients(self):
        model = seis.GradientModel(depth=[0, 300, 300, 900], vp=[3e3, 3e3, 4e3, 4e3])
        got = model.to_layers().to_frame()
        assert got.to_numpy().tolist() == [[0.0, 3000.0], [300.0, 4000.0]]

    def test_boundaries(self):
        """Named at one depth each, for TauP."""
        model = seis.GradientModel(
            depth=[0, 35, 35, 60], vp=6000, discontinuity=["", "moho", None, "cmb iocb"]
        )
        assert model.to_frame()["discontinuity"].tolist() == [
            "",
            "moho",
            "",
            "cmb iocb",
        ]
        assert model._boundaries() == {"moho": 35.0, "cmb": 60.0, "iocb": 60.0}
        assert list(model.replace(discontinuity=None).to_frame()) == ["depth", "vp"]
        assert list(model.at(depth=0)) == ["vp"]
        for names, message in [
            (["moho", "moho", "", ""], "at one depth, got 'moho' at 35 m"),
            (["", "Moho", "", ""], "must be moho, cmb, iocb or empty.* got 'Moho'"),
            (["", "moho"], "a text for each of the 4 points, got 2"),
        ]:
            with pytest.raises(ValueError, match=f"discontinuity: .*{message}"):
                model.replace(discontinuity=names)
        with pytest.raises(ValueError, match=r"depth\[2\]: must not be above the poi"):
            seis.GradientModel(depth=[0, 5, 4], vp=6000)


class TestSection:
    GROUND = seis.LayeredModel(**TWO)

    def test_the_material_at_a_place(self):
        basin = seis.Body(**BASIN, vp=1800, vs=700)
        dyke = seis.Body(
            x=[300, 500, 500, 300], depth=[90, 90, 600, 600], vp=6e3, vs=3e3
        )
        model = seis.SectionModel(
            self.GROUND, surface=HILL, bodies=[basin, dyke], cavities=[TUNNEL]
        )
        # in the basin, under it, in the dyke that lies over it, in the hill, below
        got = model.at(x=[250, 200, 400, 1200, 1200], depth=[50, 150, 100, -90, 300])
        assert got["vp"].tolist() == [1800.0, 3000.0, 6000.0, 3000.0, 4500.0]
        assert model.at(x=400, depth=10) == {"vp": 1800.0, "vs": 700.0}
        assert model.at(x=[[0], [1]], depth=[0, 1, 2])["vs"].shape == (2, 3)
        for place, message in [
            ({"x": 1000, "depth": -46}, "depth: must be below the ground, got -46.0"),
            ({"x": 1200, "depth": 30}, "depth: must not be in a cavity, got 30.0"),
            ({"x": 3001, "depth": 0}, "x: must be from 0 to 3000 m, where the lines"),
        ]:
            with pytest.raises(ValueError, match=re.escape(message)):
                model.at(**place)
        text = "SectionModel, layers, surface, bodies (2), cavities (1):\n"
        assert repr(model) == text + str(self.GROUND.to_frame())

    def test_bent_layers(self):
        line = pd.DataFrame({"x": [-500, 1000], "depth": [300, 600]})
        model = seis.SectionModel(self.GROUND, surface=HILL, interfaces={1: line})
        got = model.at(x=[0, 1000, 1000], depth=[400, 599, 600])
        assert got["vp"].tolist() == [4500.0, 3000.0, 4500.0]
        with pytest.raises(ValueError, match="x: must be from 0 to 1000 m"):
            model.at(x=1001, depth=0)

    def test_its_parts(self):
        """As they were given, in copies."""
        basin = seis.Body(**BASIN, vp=1800, vs=700)
        model = seis.SectionModel(
            self.GROUND,
            surface=HILL,
            interfaces={1: HILL + 200},
            bodies=[basin],
            cavities=[TUNNEL],
        )
        assert model.layers is self.GROUND and model.bodies == (basin,)
        for table, want in [
            (model.surface, HILL),
            (model.interfaces[1], HILL + 200),
            (model.cavities[0], TUNNEL),
        ]:
            pd.testing.assert_frame_equal(table, want.astype(float))
            table["depth"] = 0.0
        pd.testing.assert_frame_equal(model.surface, HILL.astype(float))
        bare = model.replace(surface=None, interfaces=None, bodies=(), cavities=())
        assert bare.surface is None and bare.interfaces == {}
        assert bare.at(x=-1e9, depth=0)["vp"] == 3000.0
        assert repr(bare).startswith("SectionModel, layers:\n")
        with pytest.raises(AttributeError):
            basin.vp = 5
        with pytest.raises(ValueError, match="read-only"):
            basin.x[0] = 5

    @pytest.mark.parametrize(
        "change, error, message",
        [
            (
                {"layers": TWO},
                TypeError,
                "layers: must be a seis.LayeredModel, got dict",
            ),
            ({"surface": HILL.assign(z=0)}, ValueError, "surface: takes no column z"),
            ({"surface": HILL[["x"]]}, ValueError, "surface: there is no column depth"),
            (
                {"surface": HILL[:1]},
                ValueError,
                "surface.x and surface.depth: must be at",
            ),
            (
                {"surface": HILL[::-1]},
                ValueError,
                "surface.x[1]: must increase from row",
            ),
            ({"surface": HILL * np.nan}, ValueError, "surface.x[0]: must be finite"),
            ({"interfaces": [HILL]}, TypeError, "interfaces: must be a dict of tables"),
            (
                {"interfaces": {2: HILL}},
                ValueError,
                "rows of deeper layers, [1], got 2",
            ),
            (
                {"surface": HILL, "interfaces": {1: HILL - 9000}},
                ValueError,
                "surface and interfaces: must have a part of x in common",
            ),
            (
                {"interfaces": {1: HILL}},
                ValueError,
                "layer 0 must have some thickness everywhere, got none at x = 0 m; a "
                "layer that ends is one of the bodies",
            ),
            (
                {"bodies": [TUNNEL]},
                TypeError,
                "bodies[0]: must be a seis.Body, got Data",
            ),
            (
                {"bodies": [seis.Body(**BASIN, vp=1800)]},
                ValueError,
                "bodies[0]: must have the numbers of the layers, vp and vs, got vp",
            ),
            (
                {"cavities": TUNNEL},
                TypeError,
                "cavities[0]: must be a DataFrame, got str",
            ),
            (
                {"cavities": [TUNNEL[:2]]},
                ValueError,
                "cavities[0].x and cavities[0].depth: must be at least 3 corners",
            ),
        ],
    )
    def test_what_is_none(self, change, error, message):
        with pytest.raises(error, match=re.escape(message)):
            seis.SectionModel(**({"layers": self.GROUND} | change))

    def test_an_outline_has_corners(self):
        with pytest.raises(ValueError, match=r"x\[0\]: two neighbouring corners must"):
            seis.Body(x=[1, 2, 3, 1], depth=[0, 0, 1, 0], vp=1800)
        with pytest.raises(ValueError, match="equally many, got 3 and 4"):
            seis.Body(x=[1, 2, 3], depth=[0, 0, 1, 0], vp=1800)


class TestGrid:
    def test_the_material_at_a_place(self):
        """That of the cell that begins at the node before it."""
        vp = 5000.0 + np.arange(24).reshape(2, 3, 4)
        model = grid(vp=vp, vs=vp / 2, density=2700)
        assert model.at(x=0, y=0, depth=0)["vp"] == 5000.0
        got = model.at(x=1999, y=[0, 999, 1000], depth=3999.0)
        assert got["vp"].tolist() == [5015.0, 5015.0, 5019.0]
        assert got["vs"].tolist() == [2507.5, 2507.5, 2509.5]
        assert got["density"].tolist() == [2700.0] * 3
        for place, message in [
            ({"x": -1}, "x: must be in the grid, from 0 to 2000 m, got -1.0"),
            ({"y": [0, 3000]}, "y[1]: must be in the grid, from 0 to 3000 m, got 3000"),
            ({"depth": np.nan}, "depth: must be finite, got nan"),
        ]:
            with pytest.raises(ValueError, match=re.escape(message)):
                model.at(**({"x": 0, "y": 0, "depth": 0} | place))
        with pytest.raises(ValueError, match=r"vp\[1, 2, 3\]: must be finite and pos"):
            model.replace(vp=np.where(vp == vp.max(), np.nan, vp))

    def test_what_it_is_made_of_may_change(self):
        """A model keeps its own numbers, once: a changed copy holds the same arrays."""
        full, column = np.full((2, 3, 4), 5000.0), np.full(4, 5000.0)
        models = [grid(vp=full), grid(vp=np.broadcast_to(column, full.shape))]
        full[:] = column[:] = 6000.0
        for model in models:
            assert model.at(x=0, y=0, depth=0)["vp"] == 5000.0
            held = [m.patches["vp"].data for m in (model, model.replace(vs=2900))]
            assert np.shares_memory(*held)

    def test_its_patches(self):
        vp = np.full((2, 3, 4), 5000, dtype=np.float32)
        model = grid(vp=vp, qp=600)
        patches = model.patches
        assert list(patches) == ["vp", "qp"]
        assert not patches["vp"].data.flags.writeable and vp.flags.writeable
        for name, patch in patches.items():
            assert patch.dims == ("x", "y", "depth") and patch.shape == (2, 3, 4)
            assert patch.get_coord("depth").units == "m"
            assert patch.attrs["quantity"] == name
            assert patch.attrs["projection"] == Projection.from_trans(FRAME).to_string()
        assert patches["vp"].attrs["grid_type"] == "VELOCITY_METERS"
        assert patches["vp"].attrs["data_units"] == "m/s"
        assert patches["qp"].attrs.get("grid_type") is None
        assert repr(model) == (
            "GridModel, 2 x 3 x 4 cells:\n"
            "x        0 to 2000 m\ny        0 to 3000 m\ndepth    0 to 4000 m\n"
            "vp       5000 to 5000 m/s\nqp       600 to 600"
        )

    @pytest.mark.parametrize(
        "axis, message",
        [
            ([0.0], "one node doesn't say how wide its cell is: give seis.get_coord("),
            ([], "must be finite nodes (m), at least one"),
            ([0.0, np.inf], "must be finite nodes (m), at least one"),
            ([0.0, 1.0, 3.0], "must increase in even steps"),
            ([1.0, 0.0], "must increase in even steps"),
            (
                seis.get_coord(start=0, step=1, shape=3, units="km"),
                "must be in m, got km",
            ),
        ],
    )
    def test_its_axes(self, axis, message):
        with pytest.raises(ValueError, match=re.escape(f"depth: {message}")):
            seis.GridModel(x=[0, 1], y=[0, 1], depth=axis, projection=FRAME, vp=5000)

    def test_one_node(self):
        one = seis.get_coord(start=5.0, step=2.0, shape=1)
        model = seis.GridModel(x=one, y=one, depth=one, projection=FRAME, vp=5000)
        assert model.at(x=5, y=6.9, depth=6)["vp"] == 5000.0
        assert model.replace(vp=6000).at(x=5, y=6.9, depth=6)["vp"] == 6000.0
        with pytest.raises(ValueError, match="projection: must say where x and y are"):
            model.replace(projection=None)
        with pytest.raises(ValueError, match=r"each of the 1 x 1 x 1 cells.* shape"):
            model.replace(vp=np.full((2, 1, 1), 5000.0))


def test_what_a_program_is_given():
    """A model, a table of layers, or a path of a file: always a model."""
    model = seis.LayeredModel(**TWO)
    assert earth.to_model(model) is model
    table = model.to_frame()
    got = earth.to_model(table[["vp", "depth_min", "vs"]])
    pd.testing.assert_frame_equal(got.to_frame(), table)
    with pytest.raises(
        TypeError, match=r"such as seis\.LayeredModel\(\), .* got tuple"
    ):
        earth.to_model((5000.0, 2900.0))
    for wrong, message in [
        (table.rename(columns={"depth_min": "depth"}), r"depth_min, got depth; .*Grad"),
        (table.assign(rho=2700), "velocity_model: takes no column rho, only depth_min"),
        (table.drop(columns="vp"), "velocity_model: there is no column vp"),
    ]:
        with pytest.raises(ValueError, match=message):
            earth.to_model(wrong)
