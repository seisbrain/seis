"""Maps, sections and magnitudes: what is drawn, and where."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.dates import date2num
from matplotlib.image import imread

import seis.warnings as sw
from seis import catalog, core, examples, viz

#: A tenth of a degree of latitude at 40° N, and of longitude (km; WGS84).
NORTH, EAST = 11.1035, 8.5394


def events(**columns) -> pd.DataFrame:
    """Three events on a cross around 40° N, 120° W, 5, 10 and 15 km deep."""
    table = {
        "time": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05"]),
        "latitude": [40.0, 40.1, 40.0],
        "longitude": [-120.0, -120.0, -119.9],
        "depth": [5000.0, 10_000.0, 15_000.0],
        "magnitude": [1.0, 2.0, np.nan],
    }
    return pd.DataFrame(table | columns)


STATIONS = pd.DataFrame(
    {
        "network": "XX",
        "station": ["A", "A", "B"],
        "channel": ["HHZ", "HHN", "HHZ"],
        "latitude": [40.2, 40.2, 39.9],
        "longitude": [-120.0, -120.0, -120.1],
        "elevation": 0.0,
    }
)


def points(ax, k=0) -> np.ndarray:
    """What the call number ``k`` drew."""
    return np.asarray(ax.collections[k].get_offsets())


def legend(ax) -> list[str]:
    return [text.get_text() for text in ax.get_legend().get_texts()]


def test_a_map_in_degrees():
    ax = viz.map_events(events(), stations=STATIONS)
    np.testing.assert_allclose(points(ax), events()[["longitude", "latitude"]])
    # a station is one triangle, below the events
    (stations,) = ax.lines
    np.testing.assert_allclose(stations.get_xydata(), [[-120, 40.2], [-120.1, 39.9]])
    assert stations.get_zorder() < ax.collections[0].get_zorder()
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Longitude (°)", "Latitude (°)")
    # a kilometre is as long to the east as to the north
    assert ax.get_aspect() == pytest.approx(NORTH / EAST, rel=0.005)
    assert ax.get_legend() is None


def test_a_map_around_a_centre():
    ax = viz.map_events(events(), stations=STATIONS, center=(40.0, -120.0))
    want = [[0, 0], [0, NORTH], [EAST, 0]]
    np.testing.assert_allclose(points(ax), want, atol=0.01)
    np.testing.assert_allclose(ax.lines[0].get_xydata()[0], [0, 2 * NORTH], atol=0.01)
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("East (km)", "North (km)")
    assert ax.get_aspect() == 1


def test_a_map_across_180_degrees():
    ax = viz.map_events(events(longitude=[179.5, -179.5, 180.0]))
    np.testing.assert_allclose(points(ax)[:, 0], [179.5, 180.5, 180.0])
    viz.map_events(events(longitude=-179.5), ax=ax)
    np.testing.assert_allclose(points(ax, 1)[:, 0], 180.5)


def test_a_map_keeps_its_longitudes():
    """What the first call decides, also one with stations alone."""
    far = STATIONS.assign(longitude=[179.5, 179.5, -179.5])
    with pytest.warns(sw.EventSkippedWarning, match="there are none"):
        ax = viz.map_events(events()[:0], stations=far)
    np.testing.assert_allclose(ax.lines[0].get_xdata(), [179.5, 180.5])
    viz.map_events(events(longitude=-179.5), ax=ax)
    np.testing.assert_allclose(points(ax, 1)[:, 0], 180.5)
    ax = viz.map_events(events(longitude=-120.0))
    for call in (1, 2):
        viz.map_events(events(longitude=[50.0, 55.0, 59.0]), ax=ax)
        np.testing.assert_allclose(points(ax, call)[:, 0], [50, 55, 59])


def test_a_map_of_the_world():
    ax = viz.map_events(events(longitude=[-170.0, 0.0, 170.0]))
    np.testing.assert_allclose(points(ax)[:, 0], [190, 0, 170])
    viz.map_events(events(longitude=[-170.0, -10.0, 10.0]), ax=ax)
    np.testing.assert_allclose(points(ax, 1)[:, 0], [190, 350, 10])
    wide = viz.map_events(events(longitude=[-90.0, 0.0, 90.0]))
    np.testing.assert_allclose(points(wide)[:, 0], [-90, 0, 90])


def test_events_on_one_line():
    """A map or a section of them is not a strip."""
    table = events(latitude=40.0, longitude=[-120.0, -119.99, -119.98], depth=0.0)
    for ax in (
        viz.map_events(table),
        viz.section(table, (40.0, -120.0), (40.0, -119.9)),
    ):
        ax.figure.canvas.draw()
        box = ax.get_window_extent()
        assert box.height > 0.09 * box.width > 20
        assert len(points(ax)) == 3


@pytest.mark.parametrize(
    ("draw", "one", "other"),
    [
        (viz.map_events, {}, {"center": (40.0, -120.0)}),
        (viz.map_events, {"center": (40.0, -121.0)}, {"center": (40.0, -120.0)}),
        (viz.section, {"end": (40.0, -119.0)}, {"end": (40.0, -118.0)}),
        (
            viz.section,
            {"end": (40.0, -119.0)},
            {"end": (40.0, -119.0), "units": "m"},
        ),
    ],
)
def test_other_axes(draw, one, other):
    """What is there would be at a wrong place: an error."""
    if draw is viz.section:
        one, other = ({"start": (40.0, -121.0)} | x for x in (one, other))
    ax = draw(events(), **one)
    with pytest.raises(ValueError, match=r"ax: holds a .*, and this is a .*: use"):
        draw(events(), ax=ax, **other)
    assert len(ax.collections) == 1


@pytest.mark.parametrize(
    ("center", "got"), [((95.0, 0.0), "95"), (40.0, "40"), ((np.nan, 0.0), "nan")]
)
def test_a_wrong_centre(center, got):
    with pytest.raises(ValueError, match=rf"center: must be \(latitude, .*{got}"):
        viz.map_events(events(), center=center)


@pytest.mark.parametrize(
    ("column", "values", "says"),
    [
        ("depth", [5.0, 10.0, 15.0], "Depth (km)"),
        ("magnitude", [1.0, 2.0, np.nan], "Magnitude"),
        ("time", date2num(events()["time"]), "Origin time (UTC)"),
        ("latitude", [40.0, 40.1, 40.0], "latitude"),
    ],
)
def test_colours(column, values, says):
    ax = viz.map_events(events(), color_by=column)
    drawn = ax.collections[0]
    np.testing.assert_allclose(np.ma.filled(drawn.get_array(), np.nan), values)
    (bar,) = ax.child_axes
    assert bar.get_ylabel() == says
    # an event without a value is grey
    ax.figure.canvas.draw()
    grey = [np.allclose(color, (0.6, 0.6, 0.6, 1)) for color in drawn.get_facecolors()]
    assert grey == np.isnan(values).tolist()


def test_colours_that_no_event_has():
    ax = viz.map_events(events(magnitude=np.nan), color_by="magnitude")
    assert len(points(ax)) == 3
    assert not ax.child_axes
    np.testing.assert_allclose(ax.collections[0].get_facecolors(), [[0.6] * 3 + [1]])


def test_a_wrong_column():
    """The error has the right ones, and the axes stay as they were."""
    ax = plt.subplots()[1]
    with pytest.raises(ValueError, match=r"color_by: .*'depth'.*'magnitude'.*'deep'"):
        viz.map_events(events(), color_by="deep", ax=ax)
    assert not ax.collections


def test_calls_on_one_axes_look_different():
    """Also without colours, and the legend names them."""
    ax = viz.map_events(events(), label="before")
    assert viz.map_events(events(), label="after", ax=ax) is ax
    assert legend(ax) == ["before", "after"]
    a, b = ax.collections
    assert not np.allclose(a.get_facecolors(), b.get_facecolors())
    paths = [drawn.get_paths()[0].vertices for drawn in (a, b)]
    assert paths[0].shape != paths[1].shape


def test_one_scale_of_colours():
    """A depth has one colour, whichever call drew it, and there is one bar."""
    ax = viz.map_events(events(depth=[5000.0, 5500.0, 6000.0]), color_by="depth")
    viz.map_events(events(depth=[6000.0, 7000.0, 8000.0]), color_by="depth", ax=ax)
    ax.figure.canvas.draw()
    a, b = (drawn.get_facecolors() for drawn in ax.collections)
    np.testing.assert_allclose(a[2], b[0])
    (bar,) = ax.child_axes
    np.testing.assert_allclose(bar.get_ylim(), [5, 8])
    with pytest.raises(ValueError, match=r"color_by: the colours .* 'depth'"):
        viz.map_events(events(), color_by="magnitude", ax=ax)
    assert len(ax.collections) == 2


def test_the_scale_does_not_depend_on_the_order():
    """Also where the first events have one value, for which a bar alone has a wider
    scale, and with a value that is none."""
    one = events(magnitude=2.0)
    more = events(magnitude=[2.1, 2.2, np.inf])
    for first, second in ((one, more), (more, one)):
        ax = viz.map_events(first, color_by="magnitude")
        viz.map_events(second, color_by="magnitude", ax=ax)
        ax.figure.canvas.draw()
        assert [c.get_clim() for c in ax.collections] == [(2.0, 2.2)] * 2
        np.testing.assert_allclose(ax.child_axes[0].get_ylim(), [2.0, 2.2])


def test_the_text_of_the_bar_is_the_users():
    ax = viz.map_events(events(), color_by="depth")
    ax.child_axes[0].set_ylabel("Tiefe (km)")
    viz.map_events(events(), color_by="depth", ax=ax)
    with pytest.raises(ValueError, match=r"color_by: the colours .* 'depth'"):
        viz.map_events(events(), color_by="time", ax=ax)


def test_colours_of_times_are_utc():
    with plt.rc_context({"timezone": "America/New_York"}):
        ax = viz.map_events(events(), color_by="time")
        ax.figure.canvas.draw()
        first = ax.child_axes[0].get_yticklabels()[0]
        assert first.get_position()[1] == date2num(np.datetime64("2024-01-01"))
        assert first.get_text() == "Jan-01"  # (midnight, not 19:00 of the day before)


@pytest.mark.parametrize("color_by", [None, "depth"])
def test_the_picture_holds_the_legend(color_by, tmp_path):
    """Beside the axes, or above them where a colour bar is: it covers no event, and
    a file has all of it."""
    ax = viz.map_events(events(), color_by=color_by, label="a rather long name")
    ax.figure.savefig(tmp_path / "map.png")
    height, width, _ = imread(tmp_path / "map.png").shape
    box = ax.get_legend().get_window_extent()
    assert box.x0 >= 0 and box.y0 >= 0
    assert box.x1 <= width and box.y1 <= height
    inside = ax.get_window_extent()
    assert box.x0 >= inside.x1 or box.y0 >= inside.y1


def test_a_section():
    ax = viz.section(events(), (40.0, -120.05), (40.0, -119.8))
    want = [[EAST / 2, 5], [EAST / 2, 10], [EAST * 1.5, 15]]
    np.testing.assert_allclose(points(ax), want, atol=0.02)
    # depth goes down from sea level, on the scale of the distance
    bottom, top = ax.get_ylim()
    assert bottom > 15 and -1 < top <= 0
    np.testing.assert_allclose(ax.get_xlim(), [0, EAST * 2.5], atol=0.01)
    assert ax.get_aspect() == 1
    assert ax.get_xlabel() == "Distance along the section (km)"
    assert ax.get_ylabel() == "Depth (km)"


def test_a_section_draws_what_is_near_it():
    """Not beyond its ends, nor further from it than asked. A second call leaves the
    axis of the depth as it is."""
    line = (40.0, -120.05), (40.0, -119.95)
    ax = viz.section(events(), *line, units="m")
    np.testing.assert_allclose(points(ax)[:, 1], [5000, 10_000])
    viz.section(events(), *line, units="m", distance_max=5000.0, ax=ax)
    np.testing.assert_allclose(points(ax, 1)[:, 1], [5000])
    assert ax.yaxis_inverted()
    assert ax.get_ylabel() == "Depth (m)"


def test_events_at_the_ends_of_a_section():
    ends = (40.0, -120.0), (40.1, -119.9)
    table = pd.DataFrame(ends, columns=["latitude", "longitude"]).assign(depth=1000.0)
    assert len(points(viz.section(table, *ends))) == 2


def test_no_event_near_a_section():
    with pytest.warns(sw.EventSkippedWarning, match="there are none"):
        ax = viz.section(events(), (50.0, 0.0), (50.0, 1.0))
    assert not len(points(ax))


def test_a_slanted_section():
    """To the north-east: an event on the line, and one beside it."""
    table = events(latitude=[40.05, 40.05, 41], longitude=[-119.95, -120.0, -120])
    ax = viz.section(table, (40.0, -120.0), (40.1, -119.9))
    along = np.hypot(NORTH, EAST) / 2
    beside = (NORTH / 2) ** 2 / along
    np.testing.assert_allclose(points(ax)[:, 0], [along, beside], atol=0.01)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"end": (40.0, -120.0)}, "end: must be another place than start"),
        ({"start": (100.0, 0.0)}, "start: must be"),
        ({"distance_max": 0.0}, "distance_max: must be positive"),
        ({"units": "miles"}, "units: must be 'km' or 'm', got 'miles'"),
    ],
)
def test_wrong_sections(change, message):
    call = {"start": (40.0, -120.0), "end": (40.0, -119.0)} | change
    with pytest.raises(ValueError, match=message):
        viz.section(events(), **call)


def test_events_without_a_place_or_a_depth():
    """They are left out, with one warning."""
    table = events(latitude=[40.0, np.nan, 40.0], depth=[np.nan, 1.0, 9000.0])
    with pytest.warns(sw.EventSkippedWarning, match="latitude, longitude") as said:
        ax = viz.map_events(table)
    assert len(said) == 1
    assert len(points(ax)) == 2
    with pytest.warns(sw.EventSkippedWarning, match="depth"):
        ax = viz.section(table, (40.0, -120.1), (40.0, -119.8))
    np.testing.assert_allclose(points(ax)[:, 1], [9])


#: What `seis.catalog.b_value()` gives.
FIT = {
    "a_value": 3.0,
    "b_value": 1.0,
    "b_value_uncertainty": 0.05,
    "completeness_magnitude": 1.0,
    "magnitude_bin": 0.5,
}


@pytest.mark.parametrize(
    "draw",
    [
        viz.map_events,
        lambda e: viz.map_events(e, color_by="depth", center=(0, 0)),
        lambda e: viz.section(e, (0, 0), (0, 1), color_by="depth"),
        viz.magnitude_frequency,
        lambda e: viz.magnitude_frequency(e, FIT),
    ],
)
def test_no_events(draw):
    """Empty axes, with their names, and one warning."""
    with pytest.warns(sw.EventSkippedWarning, match="there are none") as said:
        ax = draw(events()[:0])
    assert len(said) == 1
    assert ax.get_xlabel() and ax.get_ylabel()
    drawn = [points(ax, k) for k in range(len(ax.collections))]
    assert not any(len(x) for x in drawn + [line.get_xdata() for line in ax.lines])
    ax.figure.canvas.draw()


def test_one_event():
    ax = viz.map_events(events()[:1])
    assert len(points(ax)) == 1
    ax = viz.section(events()[:1], (40.0, -120.1), (40.0, -119.9))
    np.testing.assert_allclose(points(ax), [[EAST, 5]], atol=0.01)
    ax = viz.magnitude_frequency(events()[:1])
    assert ax.lines[0].get_xydata().tolist() == [[1, 1]]
    ax.figure.canvas.draw()


def test_many_events_are_smaller():
    many = pd.concat([events()] * 2000, ignore_index=True)
    sizes = [viz.map_events(e).collections[0].get_sizes()[0] for e in (events(), many)]
    assert sizes[0] > 4 * sizes[1]


def test_the_catalog_stays_as_it_was():
    ex = examples.load()
    line = (40, -121), (40, -119)
    table, own = events(), core.to_catalog(ex.catalog).copy()
    before = table.copy(), own.copy()
    viz.map_events(table, stations=ex.inventory, color_by="depth")
    viz.section(table, *line, color_by="time")
    viz.section(own, *line, color_by="time")
    pd.testing.assert_frame_equal(table, before[0])
    assert own == before[1]


def test_magnitudes():
    """Each bin with events has the number of them and of the larger ones."""
    table = pd.DataFrame({"magnitude": [1.0, 1.04, 1.2, 1.25, 3.0]})
    ax = viz.magnitude_frequency(table, label="mine")
    (drawn,) = ax.lines
    want = [[1.0, 5], [1.2, 3], [1.3, 2], [3.0, 1]]
    np.testing.assert_allclose(drawn.get_xydata(), want)
    assert ax.get_yscale() == "log"
    assert ax.get_ylabel() == "Events of this magnitude or larger"
    assert legend(ax) == ["mine"]


def test_the_law():
    """From the completeness magnitude to the largest bin of the fit, whose bins the
    events are counted in too."""
    table = pd.DataFrame({"magnitude": [0.6, 1.1, 1.3, 2.9]})
    ax = viz.magnitude_frequency(table, FIT)
    counts, law = ax.lines
    want = [[0.5, 4], [1, 3], [1.5, 2], [3, 1]]
    np.testing.assert_allclose(counts.get_xydata(), want)
    want = [[1, 10**2.25], [3, 10**0.25]]
    np.testing.assert_allclose(law.get_xydata(), want)
    assert legend(ax) == ["b = 1.00 ± 0.05"]
    viz.magnitude_frequency(table, FIT, ax=ax)
    assert ax.lines[3].get_linestyle() != law.get_linestyle()


def test_magnitudes_that_are_not_rounded():
    """A fit without bins: a point for each event."""
    table = pd.DataFrame({"magnitude": [1.01, 1.02, 1.5]})
    ax = viz.magnitude_frequency(table, FIT | {"magnitude_bin": 0})
    np.testing.assert_allclose(ax.lines[0].get_xdata(), table["magnitude"])


def test_the_law_lies_on_the_events():
    """With what seis fits: within a tenth of the numbers where they are large."""
    magnitudes = 0.95 + np.random.default_rng(0).exponential(0.434, 5000)
    table = pd.DataFrame({"magnitude": magnitudes})
    fit = {"magnitude_bin": 0.1} | catalog.b_value(table, 1.2)
    drawn, law = viz.magnitude_frequency(table, fit).lines
    m, n = drawn.get_data()
    use = (m >= 1.2) & (n > 200)
    line = np.interp(m[use], law.get_xdata(), np.log10(law.get_ydata()))
    np.testing.assert_allclose(10**line, n[use], rtol=0.1)


def test_another_fit():
    for name in FIT:
        less = {key: value for key, value in FIT.items() if key != name}
        with pytest.raises(ValueError, match=rf"fit: .*b_value\(\), got no {name}"):
            viz.magnitude_frequency(events(), less)


def test_an_event_without_a_magnitude():
    with pytest.warns(sw.EventSkippedWarning, match="without a magnitude"):
        ax = viz.magnitude_frequency(events())
    np.testing.assert_allclose(ax.lines[0].get_xydata(), [[1, 2], [2, 1]])


def test_show(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))
    viz.map_events(events())
    assert not shown
    viz.map_events(events(), show=True)
    assert shown == [True]


def test_import_without_matplotlib():
    """`seis.viz` can be imported; only a picture needs it."""
    code = "import sys; sys.modules['matplotlib'] = None; from seis import viz"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_error_without_matplotlib(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r"pip install 'seis\[viz\]'"):
        viz.map_events(events())
