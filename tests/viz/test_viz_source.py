"""The stereonet and spectra: what is drawn, and where."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from matplotlib.path import Path

import seis.source.hash as hash
from seis import core, examples, source, viz
from seis.locate import hypoinverse
from seis.warnings import EventSkippedWarning


def legend(ax) -> list[str]:
    return [text.get_text() for text in ax.get_legend().get_texts()]


def dots(ax) -> dict[str, np.ndarray]:
    return {c.get_label(): np.asarray(c.get_offsets()) for c in ax.collections}


def at(azimuth, plunge) -> list[float]:
    """Where a direction is on the net: equal area, with r = √2 sin(i/2)."""
    r = np.sqrt(2) * np.sin(np.radians(90 - plunge) / 2)
    return [r * np.sin(np.radians(azimuth)), r * np.cos(np.radians(azimuth))]


def event(strike, dip, rake, azimuth=(), takeoff=(), polarity=(), **arrivals):
    """An event with a mechanism, and P picks with rays."""
    ids = [f"pick/{k}" for k in range(len(azimuth))]
    picks = {"event_id": "one", "resource_id": ids, "polarity": list(polarity)}
    picks |= {"station": "A", "time": pd.Timestamp("2024-01-01")}
    rays = {"pick_id": ids, "azimuth": azimuth, "takeoff_angle": takeoff}
    rays |= {"event_id": "one", "origin_id": "place", "phase": "P"} | arrivals
    place = {"latitude": 40.0, "longitude": -120.0, "depth": 8e3, "event_id": ["one"]}
    planes = {"strike_1": [strike], "dip_1": [dip], "rake_1": [rake]}
    return core.to_tables(
        {
            "origins": pd.DataFrame(place | {"resource_id": "place"}),
            "picks": pd.DataFrame(picks),
            "arrivals": pd.DataFrame(rays),
            "focal_mechanisms": pd.DataFrame({"event_id": ["one"]} | planes),
        }
    )


def test_planes():
    planes = pd.DataFrame({"strike": [30.0, 0.0, 77.0], "dip": [60.0, 90.0, 0.0]})
    ax = viz.stereonet(planes, label="faults")
    assert legend(ax) == ["faults"]
    (line,) = ax.lines
    x, y = line.get_data()
    ends = np.flatnonzero(np.isnan(x))
    assert len(ends) == 3
    # from the strike over the dip direction, down 60 degrees, to the other end
    for k, place in ((0, at(30, 0)), (90, at(120, 60)), (180, at(210, 0))):
        np.testing.assert_allclose([x[k], y[k]], place, atol=1e-12)
    vertical, level = (slice(a + 1, b) for a, b in pairwise(ends))
    np.testing.assert_allclose(x[vertical], 0, atol=1e-12)
    np.testing.assert_allclose(np.hypot(x[level], y[level]), 1)


@pytest.mark.parametrize("mechanism", [(30, 60, 90), (200, 35, -70), (110, 85, 10)])
def test_polarities_near_the_nodal_planes(mechanism):
    """Rays 3 degrees off the planes, up and down, are on the side of the plane
    where the radiation of the moment tensor has their polarity."""
    rr, tt, pp, rt, rp, tp = source.double_couple_tensor(*mechanism, 1.0)
    tensor = np.array([[rr, rt, rp], [rt, tt, tp], [rp, tp, pp]])  # up, south, east
    normals = np.linalg.eigh(tensor)[1][:, [2, 0]] @ [[1, 1], [1, -1]] / np.sqrt(2)
    rays = []
    for k in (0, 1):
        normal, other = normals[:, k], normals[:, 1 - k]
        third = np.cross(normal, other)
        for turn in np.radians(np.arange(7, 360, 15)):
            inside = np.cos(turn) * other + np.sin(turn) * third
            for off in np.radians([-3, 3]):
                rays.append(np.cos(off) * inside + np.sin(off) * normal)
    up, south, east = rays = np.array(rays).T
    motion = np.einsum("ik,ij,jk->k", rays, tensor, rays)
    takeoff = np.degrees(np.arccos(-up))
    assert takeoff.min() < 80 and takeoff.max() > 100
    azimuth = np.degrees(np.arctan2(east, -south)) % 360
    polarity = np.where(motion > 0, "positive", "negative")
    ax = viz.stereonet(event(*mechanism, azimuth, takeoff, polarity))
    assert legend(ax) == ["up", "down"]
    # the parts of the net between each drawn plane and the edge it dips to
    x, y = ax.lines[0].get_data()
    parts = []
    for k in (0, 182):
        curve = np.array([x[k : k + 181], y[k : k + 181]]).T
        edge = np.arctan2(*curve[0]) + np.linspace(np.pi, 0, 181)
        parts.append(Path(np.vstack([curve, np.array([np.sin(edge), np.cos(edge)]).T])))
    (tension,) = (line for line in ax.lines if line.get_marker() == "$T$")
    for name, points in dots(ax).items():
        # the first motion is up at T, and changes across each plane
        crossed = [
            part.contains_points(points) != part.contains_point(tension.get_xydata()[0])
            for part in parts
        ]
        assert np.array_equal(crossed[0] == crossed[1], [name == "up"] * len(points))
    assert sum(map(len, dots(ax).values())) == rays.shape[1]


def test_rays():
    """One that goes up is at its opposite; the ray's own azimuth goes first."""
    one = event(
        30,
        60,
        90,
        [90.0, 90.0, 10.0, 10.0, np.nan, 50.0, 60.0],
        [30.0, 150.0, 40.0, 40.0, 40.0, 40.0, np.nan],
        ["positive", "negative", "positive", "undecidable", *["positive"] * 3],
        takeoff_azimuth=[np.nan, np.nan, 200.0] + [np.nan] * 4,
        phase=["P", "Pg", "P", "P", "P", "S", "P"],
    )
    drawn = dots(viz.stereonet(one))
    np.testing.assert_allclose(drawn["up"], [at(90, 60), at(200, 50)])
    np.testing.assert_allclose(drawn["down"], [at(270, 60)], atol=1e-12)
    assert not dots(viz.stereonet(one, polarities=False))


def test_rays_of_the_origin_of_the_mechanism():
    """A relocated event has them still, and those of another origin are not drawn."""
    one = event(30, 60, 90, [90.0], [30.0], ["positive"], phase="")
    new = one.origins.assign(resource_id="new", preferred=True)
    origins = pd.concat([one.origins.assign(preferred=False), new])
    found = one.focal_mechanisms.assign(triggering_origin_id="place")
    picks = one.picks.assign(phase_hint="P")
    moved = one.replace(origins=origins, focal_mechanisms=found, picks=picks)
    np.testing.assert_allclose(dots(viz.stereonet(moved))["up"], [at(90, 60)])
    other = moved.replace(arrivals=one.arrivals.assign(origin_id="new"))
    assert not dots(viz.stereonet(other))
    unnamed = other.replace(focal_mechanisms=one.focal_mechanisms)
    np.testing.assert_allclose(dots(viz.stereonet(unnamed))["up"], [at(90, 60)])


def test_axes_of_a_mechanism():
    ax = viz.stereonet(event(30, 60, 90))
    letters = {line.get_marker(): line.get_xydata()[0] for line in ax.lines[1:]}
    np.testing.assert_allclose(letters["$P$"], at(120, 15), atol=1e-9)
    np.testing.assert_allclose(letters["$T$"], at(300, 75), atol=1e-9)


def test_mechanisms_of_hash():
    """That of an event with its polarities, the true one over it, and all."""
    data = examples.load()
    located = hypoinverse.locate(data.catalog, data.inventory, data.model).catalog
    found = core.to_tables(
        hash.focal_mechanisms(located, data.inventory, data.model).catalog
    )
    one = found.focal_mechanisms["event_id"].iloc[0]
    ax = viz.stereonet(found, event_id=one, label="HASH")
    motions = found.picks.query("event_id == @one and polarity != ''")["polarity"]
    assert len(dots(ax)["up"]) == (motions == "positive").sum()
    assert len(dots(ax)["down"]) == (motions == "negative").sum()
    viz.stereonet(event(30, 60, 90), label="true", ax=ax)
    assert sorted(legend(ax)) == ["HASH", "down", "true", "up"]
    first, second = ax.lines[0], ax.lines[3]
    assert first.get_color() != second.get_color()
    assert first.get_linestyle() != second.get_linestyle()
    ax = viz.stereonet(found)
    n = found.focal_mechanisms["event_id"].nunique()
    assert np.isnan(ax.lines[0].get_xdata()).sum() == 2 * n
    assert not ax.collections


def test_no_mechanisms():
    with pytest.warns(EventSkippedWarning, match="there are none to draw"):
        ax = viz.stereonet(event(30, 60, 90).select([]))
    assert not ax.collections and not len(ax.lines[0].get_xdata())


def stress(azimuth, plunge, uncertainty) -> dict:
    given = {"azimuth": azimuth, "plunge": plunge, "uncertainty": uncertainty}
    return {f"s{k}_{name}": x[k - 1] for name, x in given.items() for k in (1, 2, 3)}


def test_a_stress():
    ax = viz.stereonet(stress([90.0, 0.0, 0.0], [0.0, 90.0, 0.0], [10.0, 20.0, 5.0]))
    assert legend(ax) == ["S1", "S2", "S3"]
    points, cones = ax.lines[::2], ax.lines[1::2]
    for point, place in zip(points, (at(90, 0), at(0, 90), at(0, 0)), strict=True):
        np.testing.assert_allclose(point.get_xydata()[0], place, atol=1e-12)
    # around the vertical a circle; at the edge two parts, without a line between
    np.testing.assert_allclose(np.hypot(*cones[1].get_data()), np.hypot(*at(0, 70)))
    x, y = cones[0].get_data()
    np.testing.assert_allclose(np.nanmax(np.abs(y)), np.sin(np.radians(10)))
    assert np.nanmin(x) < -0.98 and np.nanmax(x) > 0.98
    assert np.nanmax(np.hypot(np.diff(x), np.diff(y))) < 0.01
    assert len({cone.get_linestyle() for cone in cones}) == 3


def test_options_without_effect():
    planes = pd.DataFrame({"strike": [30.0], "dip": [60.0]})
    one = stress([90.0, 0.0, 0.0], [0.0, 90.0, 0.0], [10.0, 20.0, 5.0])
    for result in (planes, one):
        with pytest.raises(ValueError, match="event_id: is for the events"):
            viz.stereonet(result, event_id="one")
    with pytest.raises(ValueError, match="label: is for planes"):
        viz.stereonet(one, label="mine")
    with pytest.raises(ValueError, match="dip"):
        viz.stereonet(planes[["strike"]])


# ------------------------------------------------------------- trial depths


def trials(event_id="one", **columns) -> pd.DataFrame:
    """Two places at 6, 8 and 10 km, and one at 7 km without a solution."""
    given = {
        "event_id": event_id,
        "depth": [6e3, 8e3, 10e3, 6e3, 8e3, 10e3, 7e3],
        "correlation": [0.5, 0.7, 0.6, 0.4, 0.9, 0.8, np.nan],
        "double_couple": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, np.nan],
    }
    return pd.DataFrame(given | columns)


def test_source_depth():
    """The best place of each depth, the best of all marked, whatever the order."""
    for rows in (trials(), trials()[::-1]):
        ax = viz.source_depth(rows)
        (points,) = ax.collections
        want = [[6.0, 0.5], [7.0, np.nan], [8.0, 0.9], [10.0, 0.8]]
        places = np.ma.filled(points.get_offsets(), np.nan)
        np.testing.assert_allclose(places[:, 1], [0.5, np.nan, 0.9, 0.8])
        shares = np.ma.filled(points.get_array(), np.nan)
        np.testing.assert_array_equal(shares, [0.1, np.nan, 0.5, 0.6])
        assert points.get_clim() == (0, 1)
        line, star = ax.lines
        np.testing.assert_allclose(line.get_xydata(), want)
        np.testing.assert_allclose(star.get_xydata(), [[8.0, 0.9]])
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("Depth (km)", "Correlation")
        (bar,) = ax.child_axes
        assert bar.get_ylabel() == "Share of the double couple"


def test_a_second_source_depth():
    """It looks different, and has the same colours, so one bar is enough."""
    ax = viz.source_depth(trials())
    viz.source_depth(trials("two"), ax=ax)
    assert len(ax.collections) == 2 and len(ax.child_axes) == 1
    assert ax.lines[0].get_linestyle() != ax.lines[2].get_linestyle()
    first, second = (c.get_paths()[0].vertices for c in ax.collections)
    assert first.shape != second.shape


def test_source_depth_of_several_events():
    both = pd.concat([trials(), trials("two")])
    with pytest.raises(ValueError, match="trials: must be of one event, got 2"):
        viz.source_depth(both)
    with pytest.raises(ValueError, match="correlation"):
        viz.source_depth(both.drop(columns="correlation"))


# ------------------------------------------------------------------ spectra


@pytest.fixture(scope="module")
def made():
    data = examples.make_source(n_events=2, n_stations=3)
    spec = source.spectra(data.catalog, data.waveforms)
    return data, spec


def test_spectra(made):
    """The combined ones, each with its noise, in a colour for each event."""
    _, spec = made
    ax = viz.spectra(spec)
    combined = spec.select(combined=spec.get_array("combined"))
    assert len(ax.lines) == 2 * 6
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), combined.data[0])
    noise = combined.get_array("noise")
    np.testing.assert_array_equal(ax.lines[1].get_ydata(), noise[0])
    assert ax.lines[1].get_linestyle() == ":"
    assert legend(ax) == list(dict.fromkeys(combined.get_array("event_id")))
    assert len({line.get_color() for line in ax.lines}) == 2
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert ax.get_ylabel() == "Displacement amplitude (m·s)"


def test_fits(made):
    """Each on its own spectrum, and only on those drawn."""
    data, spec = made
    fits = source.fit_spectra(data.catalog, data.inventory, data.model, spec)
    of_p = fits.assign(phase="P", spectral_level=1.0)
    ax = viz.spectra(spec.select(station="S001"), pd.concat([of_p, fits.iloc[::-1]]))
    assert legend(ax)[-1] == "fit" and len(legend(ax)) == 3
    drawn, models = ax.lines[:4:2], ax.lines[4:]
    for line, model in zip(drawn, models, strict=True):
        ratio = np.asarray(model.get_ydata() / line.get_ydata())
        assert np.nanmax(np.abs(np.log10(ratio))) < 0.05
    fit = fits.query("station == 'S001'").iloc[0]
    corner = np.interp(fit.fc, *models[0].get_data()) / fit.spectral_level
    lost = np.exp(-np.pi * fit.fc * fit.t_star)
    assert corner == pytest.approx(0.5 * lost, rel=0.01)
