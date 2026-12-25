"""What each program can take: the table `earth.PROGRAMS`, as the guide prints it."""

from __future__ import annotations

import functools
import re
from pathlib import Path

import isola_helpers
import numpy as np
import pandas as pd
import pytest

import seis
import seis.associate.octo as octo
import seis.associate.real as real
import seis.locate.hypoinverse as hypo
import seis.locate.nonlinloc as nll
import seis.source.hash as hash
import seis.source.isola as isola
import seis.synthetic.specfem2d as sf2
from seis import (
    GradientModel,
    GridModel,
    LayeredModel,
    SectionModel,
    examples,
    locate,
    source,
    surface,
    synthetic,
    taup,
)
from seis.core import earth, traveltime
from seis.locate import catalog_differential_times, growclust, hypodd

FRAME = "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
#: The numbers of three layers, or depths of nodes.
MATERIAL = {
    "vp": [5000.0, 6000.0, 8000.0],
    "vs": [2900.0, 3500.0, 4600.0],
    "density": [2600.0, 2800.0, 3300.0],
    "qp": [300.0, 600.0, 900.0],
    "qs": [150.0, 300.0, 450.0],
}
DATA = examples.load()
PICKS = DATA.catalog.picks.drop(columns="event_id")
#: In the first cell of a grid.
STATION = pd.DataFrame(
    {"network": "XX", "station": "S1", "latitude": [40.001], "longitude": -119.999}
).assign(elevation=0.0)
#: Of Green's functions; the source and the station are not in the fluid.
GRID = dict(source_depths=[2e4], receiver_depths=[2e4], distances=[1e4])
GRID |= dict(sampling_rate=1.0, duration=4.0, components=["ZDD"])


def moment_tensors(model):
    """ISOLA's from two stations and one trial depth."""
    kw = isola_helpers.quick(
        trial_depths=[8000.0], settings={"n_bootstrap": 0, "n_samples": 0}
    )
    records = isola_helpers.dataset().stream.select(station="[AB]")
    stations = isola_helpers.STATIONS.iloc[:2]
    isola.moment_tensors(isola_helpers.catalog(), stations, model, records, **kw)


#: How each program is run with a model.
RUNS = {
    "Octo": lambda model: octo.associate(PICKS, DATA.inventory, model),
    "REAL": lambda model: real.associate(
        PICKS, DATA.inventory, model, search_radius=4e4
    ),
    "HASH": lambda model: hash.focal_mechanisms(DATA.catalog, DATA.inventory, model),
    "ISOLA": moment_tensors,
    "Hypoinverse": lambda model: hypo.locate(DATA.catalog, DATA.inventory, model),
    "NonLinLoc": lambda model: nll.travel_time_grids(STATION, model, phases=["P"]),
    "HypoDD": lambda model: relocated(hypodd, model),
    "GrowClust": lambda model: relocated(growclust, model, fill_cc=1.0),
    "invert_velocity_model": lambda model: locate.invert_velocity_model(
        DATA.catalog, DATA.inventory, model, n_trials=0
    ),
    "first_arrival": lambda model: traveltime.first_arrival(model, 8e3, 1e4, "S"),
    "fit_spectra": lambda model: fit(model),
    "make_synthetic": lambda m: examples.make_synthetic(1, 4, velocity_model=m),
    "TauP": lambda m: taup.travel_time_table(m, distance_max=5e3, depth_max=5e3),
    "seis.surface": lambda model: surface.dispersion(model, [10.0]),
    "hspec96": lambda model: synthetic.hspec96.compute(model, **GRID),
    "QSEIS": lambda model: synthetic.qseis.compute(model, **GRID),
    "SPECFEM2D": lambda model: sf2.mesh(
        model, x_min=0, x_max=4e4, depth_max=2e4, frequency_max=0.2
    ),
}


def relocated(program, model, **options):
    """The example's events, relocated with a model."""
    if isinstance(model, GradientModel):  # (GrowClust's stays above the centre)
        model = model.replace(depth=model.to_frame()["depth"] / 100.0)
    dt = catalog_differential_times(DATA.catalog)
    program.relocate(
        DATA.catalog, DATA.inventory, model, differential_times=dt, **options
    )


@functools.cache
def spectra():
    """An event at two stations, and its spectra."""
    data = examples.make_source(n_events=1, n_stations=2)
    return data, source.spectra(data.catalog, data.waveforms)


def fit(model):
    """The fits of these spectra with a model."""
    data, held = spectra()
    return source.fit_spectra(data.catalog, data.inventory, model, held)


def made(kind: type, names, fluid: int | None = None):
    """A model with the numbers ``names``, whose layer ``fluid`` is one."""
    material = {n: np.array(MATERIAL[n]) for n in names}
    if fluid is not None:
        for name in {"vs", "qp", "qs"} & set(names):
            material[name][fluid] = 0.0 if name == "vs" else np.inf
    if kind is GradientModel:
        # (with a boundary around each layer, and down to the centre, for TauP)
        depth = np.repeat([0.0, 3000e3, 5000e3, 6371e3], 2)[1:-1]
        ramps = np.tile([1.0, 1.1], 3)
        return GradientModel(
            depth=depth, **{n: ramps * np.repeat(v, 2) for n, v in material.items()}
        )
    if kind is GridModel:
        cells = {n: np.broadcast_to(v, (2, 2, 3)) for n, v in material.items()}
        nodes = 1000.0 * np.arange(3)
        return GridModel(
            x=nodes[:2], y=nodes[:2], depth=nodes, projection=FRAME, **cells
        )
    layers = LayeredModel(depth_min=[0.0, 4000.0, 15000.0], **material)
    if kind is LayeredModel:
        return layers
    hill = pd.DataFrame({"x": [0.0, 2e4, 4e4], "depth": [0.0, -500.0, 0.0]})
    return SectionModel(layers, surface=hill)


def refusal(program: str, kind: type, names, fluid: int | None) -> str | None:
    """How the sentence begins with which a program refuses a model, by the guide."""
    takes = earth.PROGRAMS[program]
    if kind not in takes.kinds:
        return rf"{program} takes .+, and this is a {kind.__name__}: \w+"
    if missing := set(takes.needs) - set(names):
        words = [n for n in MATERIAL if n in missing]
        listed = ", ".join(words[:-1]) + " and " * (len(words) > 1) + words[-1]
        return rf"{program} needs {listed}, which this model doesn't have: add \w+"
    allowed = {"no": [], "on top": [0], "not on top": [1], "yes": [0, 1]}
    if fluid is not None and fluid not in allowed[takes.fluid]:
        return rf"{program} takes (no|a) fluid.*, and this model has one.*: \w+"
    return None


@pytest.mark.parametrize("program", earth.PROGRAMS)
def test_it_runs_or_says_why_not(program):
    """All kinds of models, with and without the numbers and with a fluid."""
    run = RUNS[program]
    cases = [([*MATERIAL], fluid) for fluid in (None, 0, 1)]
    cases += [([n for n in MATERIAL if n != left_out], None) for left_out in MATERIAL]
    cases[3] = (["vp"], None)  # (every model has vp)
    for kind in (LayeredModel, GradientModel, SectionModel, GridModel):
        for names, fluid in cases:
            model, message = (
                made(kind, names, fluid),
                refusal(program, kind, names, fluid),
            )
            if message is None:
                run(model)
            else:
                with pytest.raises(ValueError, match=f"^{message}"):
                    run(model)


@pytest.mark.parametrize(
    "program, model, message",
    [
        (
            "HypoDD",
            made(GradientModel, ["vp", "vs"]),
            "HypoDD takes layers, and this is a GradientModel: give "
            "model.to_layers(step=250)",
        ),
        (
            "hspec96",
            made(LayeredModel, ["vp", "vs", "density"]),
            "hspec96 needs qp and qs, which this model doesn't have: add them",
        ),
        (
            "Hypoinverse",
            made(LayeredModel, ["vp"]),
            "Hypoinverse needs vs, which this model doesn't have: add it, or give "
            "vp_vs_ratio",
        ),
        (
            "HASH",
            made(GridModel, ["vp"]),
            "HASH takes layers or gradients, and this is a GridModel: locate with "
            "seis.locate.nonlinloc and give HASH its catalog, without a model",
        ),
        (
            "GrowClust",
            made(SectionModel, ["vp", "vs"]),
            "GrowClust takes layers or gradients, and this is a SectionModel: give "
            "model.layers",
        ),
        (
            "SPECFEM2D",
            made(SectionModel, ["vp"]),
            "SPECFEM2D needs vs and density, which this model doesn't have: add them "
            "to its layers and bodies",
        ),
        (
            "NonLinLoc",
            made(LayeredModel, ["vp", "vs"], 0),
            "NonLinLoc takes no fluid, and this model has one (vs is 0): begin it "
            "below the fluid",
        ),
        (
            "GrowClust",
            made(GradientModel, ["vp", "vs"], 1),
            "GrowClust takes no fluid, and this model has one (vs is 0): end it above "
            "the fluid",
        ),
        (
            "NonLinLoc",
            made(GridModel, ["vp", "vs"], 0),
            "NonLinLoc takes no fluid, and this model has one (vs is 0): give those "
            "cells an S velocity",
        ),
        (
            "seis.surface",
            made(LayeredModel, MATERIAL, 1),
            "seis.surface takes a fluid only on top, and this model has one deeper "
            "(vs is 0): end it above the fluid",
        ),
        (
            "TauP",
            made(LayeredModel, ["vp", "vs"], 0),
            "TauP takes no fluid on top, and this model has one (vs is 0): begin it "
            "below the fluid",
        ),
    ],
)
def test_the_sentences(program, model, message):
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        earth.model_for(program, model)


def test_the_way_out_for_a_path(tmp_path):
    """There is no model yet whose method could be called."""
    path = tmp_path / "ramp.nd"
    path.write_text("0 5 2.9 2.7\n10 6 3.5 2.7\n")
    way = "give seis.io.read_velocity_model(path).to_layers(step=250)"
    with pytest.raises(ValueError, match=re.escape(f"is a GradientModel: {way}")):
        earth.model_for("HypoDD", path)


def test_the_table_of_the_guide():
    """It has a row for each program, with what `PROGRAMS` says in words."""
    guide = Path(__file__).parents[2] / "docs" / "user_guide" / "earth_models.qmd"
    table = guide.read_text(encoding="utf-8").split("| Program | Geometry |")[1]
    words = {
        "layers": LayeredModel,
        "gradients": GradientModel,
        "section": SectionModel,
        "grid": GridModel,
    }
    found = {}
    for row in table.split("\n\n")[0].splitlines()[2:]:
        names, geometry, needs, fluid = row.split("|")[1:-1]
        kinds = tuple(words[w] for w in re.findall("|".join(words), geometry))
        needs = needs.split(";")[0]
        numbers = tuple(re.findall(r"`(\w+)`", needs))
        # (a program without a name of its own has that of its module or function)
        names = re.sub(r".*\(`(.*?)`\).*", r"\1", names)
        for name in re.findall(r"[\w.]+", names):
            found[name] = kinds, numbers, fluid.strip(), "ratio" in needs
    assert found == {name: takes[:4] for name, takes in earth.PROGRAMS.items()}


def test_a_ratio_gives_the_s_velocities():
    p_only = made(LayeredModel, ["vp", "qp"])
    got = earth.model_for("Hypoinverse", p_only, vp_vs_ratio=1.75).to_frame()
    want = p_only.replace(vs=np.array(MATERIAL["vp"]) / 1.75).to_frame()
    pd.testing.assert_frame_equal(got, want)
    for ratio in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match=r"^vp_vs_ratio: must be"):
            earth.model_for("Hypoinverse", p_only, vp_vs_ratio=ratio)
    with pytest.raises(ValueError, match=r"^vp_vs_ratio: the model has S velocities"):
        earth.model_for("NonLinLoc", made(GridModel, ["vp", "vs"]), vp_vs_ratio=1.7)


def test_depths_in_km():
    """Layers within 100 m are a site's in one program, and in km in another."""
    shallow = LayeredModel(depth_min=[0, 4, 15], vp=6000, vs=3500, density=2700)
    assert earth.model_for("seis.surface", shallow) is shallow
    with pytest.warns(seis.warnings.RiskySettingWarning, match=r"velocity_model\.dep"):
        earth.model_for("Octo", shallow)


class TestPoints:
    """A model as points, for the programs that trace rays between them."""

    layers = LayeredModel(depth_min=[0, 4000], vp=[5000, 6000])
    ramp = GradientModel(depth=[0, 1000, 1000, 3000], vp=[4000, 5000, 5500, 6500])

    @pytest.mark.parametrize(
        "model, top, depth, vp",
        [
            (layers, 0.0, [0, 4000, 4000, 9000], [5000, 5000, 6000, 6000]),
            (layers, -500.0, [-500, 4000, 4000, 9000], [5000, 5000, 6000, 6000]),
            (layers, 100.0, [100, 4000, 4000, 9000], [5000, 5000, 6000, 6000]),
            (layers, 4000.0, [4000, 9000], [6000, 6000]),
            (
                ramp,
                -500.0,
                [-500, 0, 1000, 1000, 3000, 9000],
                [4000, 4000, 5000, 5500, 6500, 6500],
            ),
            (
                ramp,
                500.0,
                [500, 1000, 1000, 3000, 9000],
                [4500, 5000, 5500, 6500, 6500],
            ),
            (ramp, 1000.0, [1000, 3000, 9000], [5500, 6500, 6500]),
        ],
    )
    def test_between_two_depths(self, model, top, depth, vp):
        want = pd.DataFrame({"depth": depth, "vp": vp}, dtype=np.float64)
        pd.testing.assert_frame_equal(earth.points(model, top, 9000.0), want)

    def test_the_bottom_is_below_all(self):
        """The step at the last boundary would be a ramp down to it."""
        for model, top, last in ((self.layers, 0.0, 4000), (self.ramp, 5000.0, 5000)):
            with pytest.raises(
                ValueError, match=f"^bottom: must be below {last} m, got"
            ):
                earth.points(model, top, last)
