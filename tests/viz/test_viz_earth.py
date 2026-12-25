"""Earth models: lines against depth, or an image."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import seis
from seis import viz

CRUST = seis.LayeredModel(
    depth_min=[0, 4000, 12000], vp=[5000, 6000, 7000], vs=[2900, 3500, 4000]
)
GROUND = seis.LayeredModel(depth_min=[0, 300], vp=[3000, 4500])


def lines(ax) -> dict[str, list]:
    """The corners of each line, by its name in the legend."""
    return {line.get_label(): line.get_xydata().tolist() for line in ax.lines}


def drawn(ax, x: float, depth: float):
    """What the image has at a place: ``masked`` where it is empty."""
    left, right, bottom, top = ax.images[0].get_extent()
    values = ax.images[0].get_array()
    row = int((depth - top) / (bottom - top) * values.shape[0])
    return values[row, int((x - left) / (right - left) * values.shape[1])]


def test_layers():
    """Each from its top to that of the next, and the last for a quarter more."""
    ax = viz.velocity_model(CRUST)
    assert lines(ax) == {
        "P": [[5, 0], [5, 4], [6, 4], [6, 12], [7, 12], [7, 15]],
        "S": [[2.9, 0], [2.9, 4], [3.5, 4], [3.5, 12], [4, 12], [4, 15]],
    }
    assert ax.yaxis_inverted()
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Velocity (km/s)", "Depth (km)")


def test_a_half_space_in_metres():
    """Also from a table, as every program takes one."""
    soil = pd.DataFrame({"depth_min": [20.0], "vp": [300.0]})
    ax = viz.velocity_model(soil, units="m")
    assert lines(ax) == {"P": [[300, 20], [300, 1020]]}
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Velocity (m/s)", "Depth (m)")


def test_a_gradient_of_one_point():
    """The same velocity everywhere."""
    ax = viz.velocity_model(seis.GradientModel(depth=0, vp=5000))
    assert lines(ax) == {"P": [[5, 0], [5, 1]]}


def test_two_models_on_the_same_axes():
    """A wave has its colour, and a model its line."""
    ramp = seis.GradientModel(depth=[0, 10000], vp=[5000, 7000])
    ax = viz.velocity_model(CRUST, label="layers")
    assert viz.velocity_model(ramp, label="ramp", ax=ax) is ax
    assert [*lines(ax)] == ["layers, P", "layers, S", "ramp, P"]
    assert lines(ax)["ramp, P"] == [[5, 0], [7, 10]]
    looks = [(line.get_color(), line.get_linestyle()) for line in ax.lines]
    assert looks == [("C0", "-"), ("C1", "-"), ("C0", "--")]


def test_a_section():
    """The P velocities below the ground, and nothing in the air and in a tunnel."""
    hill = pd.DataFrame({"x": [0, 1000, 2000, 3000], "depth": [0, 0, -100, 0]})
    tunnel = pd.DataFrame({"x": [1900, 2100, 2100, 1900], "depth": [0, 0, 40, 40]})
    basin = seis.Body(x=[100, 700, 400], depth=[0, 0, 250], vp=1800)
    model = seis.SectionModel(GROUND, surface=hill, bodies=[basin], cavities=[tunnel])
    ax = viz.velocity_model(model)
    assert ax.images[0].get_extent() == pytest.approx((0, 3, 0.4, -0.1))
    for x, depth, vp in ((0.4, 0.1, 1.8), (2, -0.05, 3), (2, 0.1, 3), (1, 0.35, 4.5)):
        assert drawn(ax, x, depth) == vp
    for x, depth in ((0.4, -0.05), (2, 0.02)):
        assert drawn(ax, x, depth) is np.ma.masked
    assert ax.yaxis_inverted()
    assert ax.get_xlabel() == "Distance along the section (km)"
    assert [bar.get_ylabel() for bar in ax.child_axes] == ["P velocity (km/s)"]


def test_a_section_without_lines():
    """It has no ends, and is drawn a quarter further than its bodies."""
    dyke = seis.Body(x=[0, 400, 400, 0], depth=[0, 0, 700, 700], vp=1800)
    ax = viz.velocity_model(seis.SectionModel(GROUND, bodies=[dyke]), units="m")
    assert ax.images[0].get_extent() == pytest.approx((-100, 500, 875, 0))
    assert (drawn(ax, 200, 600), drawn(ax, 450, 600)) == (1800, 4500)
    ax = viz.velocity_model(seis.SectionModel(GROUND))
    assert drawn(ax, 0.5, 0.1) == 3


def test_a_grid():
    """Its middle row along x, each cell from its node on."""
    vp = 5000.0 + 10.0 * np.arange(4 * 3 * 2).reshape(4, 3, 2)
    model = seis.GridModel(
        x=1000.0 * np.arange(4),
        y=[-2000.0, 500.0, 3000.0],
        depth=[-1000.0, 1000.0],
        projection="SIMPLE 35.0 -117.0 0.0",
        vp=vp,
    )
    ax = viz.velocity_model(model)
    np.testing.assert_array_equal(ax.images[0].get_array(), vp[:, 1].T / 1000)
    assert ax.images[0].get_extent() == [0, 4, 3, -1]
    assert ax.yaxis_inverted()
    assert ax.get_xlabel() == "x (km), at y = 0.5 km"


def test_an_image_stands_alone():
    ax = viz.velocity_model(seis.SectionModel(GROUND))
    with pytest.raises(ValueError, match=r"^ax: the axes have a colour bar already"):
        viz.velocity_model(seis.SectionModel(GROUND), ax=ax)
    with pytest.raises(ValueError, match=r"^label: is for lines"):
        viz.velocity_model(seis.SectionModel(GROUND), label="valley")
