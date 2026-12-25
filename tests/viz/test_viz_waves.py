"""Records, dispersion and responses: what is drawn, and where."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import obspy
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.dates import date2num

import seis
from seis import examples, pick, surface, viz
from seis import waveform as wf
from seis.core import velocity

START = np.datetime64("2024-01-01T00:00:00", "ns")
RATE = 10.0


def patch(data, ids, start=0.0) -> seis.Patch:
    """Records of the channels ``ids``, from ``start`` (s) on."""
    data = np.atleast_2d(np.asarray(data, dtype=float))
    step = np.arange(data.shape[1]) * int(1e9 / RATE)
    time = START + np.timedelta64(round(start * 1e9), "ns") + step
    return seis.Patch(data, {"seed_id": ids, "time": time}, ("seed_id", "time"))


def picks(*rows) -> pd.DataFrame:
    """A table of picks from (network, station, phase, seconds after the start)."""
    table = pd.DataFrame(rows, columns=["network", "station", "phase_hint", "time"])
    table["time"] = START + pd.to_timedelta(table["time"], unit="s")
    return table.assign(event_id="one")


def pulse(at: int, height: float, n: int = 101) -> np.ndarray:
    return height * (np.arange(n) == at)


def names(ax) -> list[str]:
    return [text.get_text() for text in ax.get_yticklabels()]


def legend(ax) -> list[str]:
    return [text.get_text() for text in ax.get_legend().get_texts()]


def marks(ax, label: str) -> set[tuple]:
    """The time and the row of the marks of a phase."""
    (above,) = [c for c in ax.collections if c.get_label() == label]
    segments = np.array(above.get_segments())
    return {(round(x, 3), round(y + 0.38)) for x, y in segments.mean(axis=1)}


ONE = patch([pulse(20, 4.0), pulse(40, -2.0)], ["XX.A..HHZ", "XX.B..HHZ"])


# ------------------------------------------------------------------ records


def test_a_row_for_each_channel():
    """From the top down, zero at the name, scaled by the largest amplitude."""
    ax = viz.records(ONE, reference_time=START)
    assert names(ax) == ["XX.A..HHZ", "XX.B..HHZ"]
    assert ax.get_yticks().tolist() == [0, 1]
    assert ax.yaxis_inverted()
    first, second = (line.get_xydata() for line in ax.lines)
    np.testing.assert_allclose(first[[0, 20]], [[0, 0], [2, -0.45]])
    np.testing.assert_allclose(second[[0, 40]], [[0, 1], [4, 1.45]])
    assert ax.get_xlabel() == "Time after 2024-01-01 00:00:00 (s)"
    assert ax.get_legend() is None


def test_the_time_of_day():
    ax = viz.records(ONE)
    x = date2num(ax.lines[0].get_xdata())
    want = date2num([START, START + np.timedelta64(10, "s")])
    np.testing.assert_allclose(x[[0, -1]], want, rtol=0, atol=1e-3 / 86400)
    assert ax.get_xlabel() == "Time (UTC)"
    ax.figure.canvas.draw()


@pytest.mark.parametrize(
    "time", ["2024-01-01T00:00:02.5", pd.Timestamp(START) + pd.Timedelta("2.5s")]
)
def test_a_reference_time(time):
    ax = viz.records(ONE, reference_time=time)
    np.testing.assert_allclose(ax.lines[0].get_xdata()[[0, -1]], [-2.5, 7.5])
    assert ax.get_xlabel() == "Time after 2024-01-01 00:00:02.5 (s)"


@pytest.mark.parametrize("time", ["origin_time", [START, START], None])
def test_a_wrong_reference_time(time):
    if time is None:
        time = pd.NaT
    with pytest.raises(ValueError, match="reference_time: must be a time or the name"):
        viz.records(ONE, reference_time=time)


def test_parts_of_a_record_share_a_row():
    """On one scale; what overlaps has a row of its own."""
    parts = [
        patch(pulse(10, h), ["XX.A..HHZ"], s) for h, s in ((2, 0), (1, 20), (4, 25))
    ]
    ax = viz.records(parts, reference_time=START)
    assert names(ax) == ["XX.A..HHZ"] * 2
    one, two, three = (line.get_xydata()[10] for line in ax.lines)
    np.testing.assert_allclose([one, two], [[1, -0.45], [21, -0.225]])
    np.testing.assert_allclose(three, [26, 0.55])


def test_windows_at_their_picks():
    """Each has the time of its own pick as zero, and a row."""
    ids = ["XX.A..HHZ"]
    record = patch(pulse(100, 1.0, 400) + pulse(300, 1.0, 400), ids)
    at = picks(("XX", "A", "P", 10.0), ("XX", "A", "P", 30.0))
    at["event_id"] = ["one", "two"]
    windows = wf.trim_to(record, at, pre=1.0, post=2.0)
    ax = viz.records(windows, reference_time="reference_time")
    assert len(ax.lines) == 2
    for row, line in enumerate(ax.lines):
        x, y = line.get_data()
        np.testing.assert_allclose([x[0], x[-1]], [-1, 2])
        np.testing.assert_allclose(y[x == 0], row - 0.45)
    assert ax.get_xlabel() == "Time after reference_time (s)"
    with pytest.raises(ValueError, match="waveforms: some have no reference_time"):
        viz.records([*windows, ONE], reference_time="reference_time")


def test_picks():
    """On every row of their station, if it has a record at their time."""
    three = patch(np.ones((3, 101)), ["XX.A..HHZ", "XX.A..HHN", "XX.B..HHZ"])
    at = picks(
        ("XX", "A", "Pg", 2.0),
        ("", "B", "S", 3.0),
        ("XX", "B", "pP", 4.0),
        ("XX", "A", "S", 11.0),
        ("YY", "A", "S", 5.0),
        ("XX", "C", "S", 5.0),
        ("XX", "A", "S", 6.0),
    )
    at["evaluation_status"] = [""] * 6 + ["rejected"]
    ax = viz.records(three, at, reference_time=START)
    assert legend(ax) == ["P", "S", "other"]
    assert marks(ax, "P") == {(2, 0), (2, 1)}
    assert marks(ax, "S") == {(3, 2)}
    assert marks(ax, "other") == {(4, 2)}
    styles = {str(c.get_linestyle()) for c in ax.collections}
    assert len(styles) == 3  # (told apart in grey)
    # the trace itself is free at the pick
    ends = [s for c in ax.collections for s in c.get_segments()]
    assert all(abs(y - round(y)) >= 0.29 for s in ends for y in s[:, 1])


def test_records_without_picks():
    ax = viz.records(ONE, picks(("XX", "C", "P", 1.0)))
    assert not ax.collections
    assert not viz.records(ONE, picks()).collections


def test_synthetics():
    """Over the record of their station and component, on one scale with it: the
    larger of the two fills the row."""
    made = [
        patch(pulse(20, 8.0), ["XX.A.S1.BXZ"]),
        patch(pulse(20, 8.0), ["XX.A.S1.BXN"]),
        patch(pulse(20, 8.0), ["XX.A.S1.BXZ"], start=60.0),
    ]
    ax = viz.records(ONE, synthetics=made, reference_time=START)
    assert len(ax.lines) == 3
    record, synthetic = ax.lines[:2]
    np.testing.assert_allclose(record.get_xydata()[20], [2, -0.225])
    np.testing.assert_allclose(synthetic.get_xydata()[20], [2, -0.45])
    assert record.get_linewidth() > 2 * synthetic.get_linewidth()
    assert legend(ax) == ["synthetics"]
    with pytest.raises(ValueError, match="synthetics: none has the station"):
        viz.records(ONE, synthetics=made[1:])


def test_a_second_call_draws_over_the_same_channels():
    ax = viz.records(ONE, label="raw", reference_time=START)
    more = patch(np.ones((2, 101)), ["XX.C..HHZ", "XX.B..HHZ"])
    viz.records(more, label="made", reference_time=START, ax=ax)
    assert names(ax) == ["XX.A..HHZ", "XX.B..HHZ", "XX.C..HHZ"]
    np.testing.assert_allclose(
        [ax.lines[k].get_ydata()[0] for k in (2, 3)], [1.55, 0.55]
    )
    assert legend(ax) == ["raw", "made"]
    assert ax.lines[0].get_linestyle() != ax.lines[2].get_linestyle()
    assert to_rgba(ax.lines[0].get_color()) != to_rgba(ax.lines[2].get_color())


def test_records_without_a_signal():
    """Zeros, missing samples and no samples: a flat line, or an
    error."""
    data = np.array([np.zeros(101), np.full(101, np.nan), pulse(5, 1.0)])
    data[2, 7] = np.nan
    ax = viz.records(patch(data, ["XX.A..HHZ", "XX.B..HHZ", "XX.C..HHZ"]))
    assert (ax.lines[0].get_ydata() == 0).all()
    assert np.isnan(ax.lines[1].get_ydata()).all()
    assert np.nanmin(ax.lines[2].get_ydata()) == 1.55
    for nothing in (seis.spool([]), patch(np.zeros((1, 0)), ["XX.A..HHZ"])):
        with pytest.raises(ValueError, match="waveforms: there are none"):
            viz.records(nothing)


def test_the_names_of_many_rows_do_not_touch():
    ids = [f"XX.S{k:03d}..HHZ" for k in range(200)]
    ax = viz.records(patch(np.ones((200, 11)), ids))
    assert len(ax.lines) == 200
    assert names(ax) == [ids[int(y)] for y in ax.get_yticks()]
    ax.figure.canvas.draw()
    boxes = [text.get_window_extent() for text in ax.get_yticklabels()]
    assert 20 < len(boxes) < 200
    assert all(a.y0 >= b.y1 for a, b in pairwise(boxes))
    # a second call finds the rows whose names are not shown
    viz.records(patch(np.ones((1, 11)), [ids[1]]), ax=ax)
    assert ax.lines[-1].get_ydata()[0] == 0.55
    assert names(ax) == [ids[int(y)] for y in ax.get_yticks()]


def test_picks_of_a_picker():
    """Its table has no events."""
    waves = examples.make_source(n_events=1, n_stations=2).waveforms
    found = pick.filterpicker(waves)
    assert len(found) and "event_id" not in found
    ax = viz.records(waves, found)
    marks_there = sum(len(c.get_segments()) for c in ax.collections)
    # (above and below the trace, on the three rows of the station)
    assert marks_there == 6 * len(found)


def test_a_network_that_is_not_known():
    """A station code of two networks: which one a pick is of can't be known."""
    two = patch(np.ones((2, 101)), ["XX.A..HHZ", "YY.A..HHZ"])
    with pytest.raises(ValueError, match=r"picks: the station A is in .* XX, YY"):
        viz.records(two, picks(("", "A", "P", 1.0)))
    with pytest.raises(ValueError, match="synthetics: the station A is in"):
        viz.records(two, synthetics=patch(np.ones(101), [".A..BXZ"]))
    # (of other stations it does not matter)
    assert not viz.records(two, picks(("", "B", "P", 1.0))).collections
    ax = viz.records(two, picks(("YY", "A", "P", 1.0)), reference_time=START)
    assert marks(ax, "P") == {(1, 1)}


def test_which_window_is_not_known():
    """One of two records of a channel over both: it could be either."""
    ids = ["XX.A..HHZ"]
    at = {"reference_time": START}
    both = [patch(pulse(10, h), ids) for h in (1, 2)]
    ax = viz.records(both, **at)
    with pytest.raises(ValueError, match=r"ax: has 2 row\(s\) of XX.A..HHZ, .* 1:"):
        viz.records(both[1], ax=ax, **at)
    assert len(ax.lines) == 2
    viz.records(both, ax=ax, **at)
    assert [line.get_ydata()[0] for line in ax.lines] == [0, 1, 0, 1]


@pytest.mark.parametrize("ids", [["one", "two"], None])
def test_a_window_goes_over_that_of_its_pick(ids):
    """Whatever the order, one alone, and also of a picker's picks."""
    record = patch(pulse(100, 1.0, 400) + pulse(305, 1.0, 400), ["XX.A..HHZ"])
    at = picks(("XX", "A", "P", 10.0), ("XX", "A", "P", 30.0))
    at = at.assign(event_id=ids) if ids else at.drop(columns="event_id")
    windows = wf.trim_to(record, at, pre=1, post=2)
    ax = viz.records(windows, reference_time="reference_time")
    want = [line.get_xydata() for line in ax.lines]
    viz.records([windows[1], windows[0]], reference_time="reference_time", ax=ax)
    viz.records(windows[1], reference_time="reference_time", ax=ax)
    for line, k in zip(ax.lines[2:], (1, 0, 1), strict=True):
        np.testing.assert_allclose(line.get_xydata(), want[k])
    assert names(ax) == ["XX.A..HHZ"] * 2
    # at their times all are on one row
    ax = viz.records(windows)
    viz.records(windows[1], ax=ax)
    assert names(ax) == ["XX.A..HHZ"]


def test_two_calls_with_synthetics():
    """Each has its own colour and name, and a phase is named once."""
    at, made = picks(("XX", "A", "P", 2.0)), patch(pulse(20, 8.0), ["XX.A..BXZ"])
    ax = viz.records(ONE, at, synthetics=made, label="one")
    viz.records(ONE, at, synthetics=made, label="two", ax=ax)
    assert legend(ax) == ["one, synthetics", "one", "P", "two, synthetics", "two"]
    thin = [line for line in ax.lines if line.get_linewidth() < 1]
    assert thin[0].get_color() != thin[1].get_color()
    assert thin[0].get_linestyle() != thin[1].get_linestyle()


def test_axes_that_share_their_times():
    """One ruler can't have the time of day and seconds."""
    top, below = plt.subplots(2, 1, sharex=True)[1]
    viz.records(ONE, ax=top)
    with pytest.raises(ValueError, match="ax: shares its times with axes of"):
        viz.records(ONE, reference_time=START, ax=below)
    viz.records(ONE, ax=below)


def test_a_cleared_neighbour():
    """The rows of the other axes stay where they are."""
    left, right = plt.subplots(1, 2, sharey=True)[1]
    viz.records(patch(np.ones(101), ["XX.A..HHZ"]), ax=left)
    viz.records(patch(np.ones(101), ["XX.B..HHZ"]), ax=right)
    left.clear()
    viz.records(patch(np.ones(101), ["XX.C..HHZ"]), ax=left)
    assert left.lines[0].get_ydata()[0] == -0.45
    assert names(left) == ["XX.C..HHZ", "XX.B..HHZ"]


def test_axes_that_share_their_rows():
    """Side by side: the rows of both have the names of both."""
    left, right = plt.subplots(1, 2, sharey=True)[1]
    viz.records(ONE, ax=left)
    viz.records(patch(np.ones(101), ["XX.B..HHZ"]), ax=right)
    assert right.lines[0].get_ydata()[0] == 0.55
    assert [text for text in names(left) if text] == ["XX.A..HHZ", "XX.B..HHZ"]
    viz.records(ONE, ax=plt.subplots(1, 2, sharey=True)[1][1])


def test_the_lowest_integer():
    """It has no positive counterpart."""
    data = np.zeros((1, 11), dtype=np.int16)
    data[0, 5] = -(2**15)
    time = START + np.arange(11) * np.timedelta64(1, "s")
    coords = {"seed_id": ["XX.A..HHZ"], "time": time}
    ax = viz.records(seis.Patch(data, coords, ("seed_id", "time")))
    assert ax.lines[0].get_ydata()[5] == pytest.approx(0.45)


def test_the_time_of_day_is_utc():
    with plt.rc_context({"timezone": "America/New_York"}):
        ax = viz.records(ONE)
        ax.figure.canvas.draw()
        assert ax.xaxis.get_offset_text().get_text().startswith("2024-Jan-01")


@pytest.mark.parametrize(
    ("draw", "one", "other"),
    [
        (viz.records, {}, {"reference_time": START}),
        (viz.records, {"reference_time": START}, {"reference_time": "2024-01-02"}),
        (viz.dispersion, {}, {"against": "frequency"}),
        (viz.dispersion, {}, {"units": "m"}),
        (viz.response, {}, {"phase": True}),
        (viz.response, {}, {"output": "ACC"}),
        (viz.response, {"phase": True}, {"phase": True, "output": "ACC"}),
    ],
)
def test_other_units_on_one_axes(draw, one, other, channel):
    """What is there would get another meaning: an error, and nothing drawn."""
    of = {viz.records: ONE, viz.dispersion: curves(), viz.response: channel}[draw]
    ax = draw(of, **one)
    before = len(ax.lines), ax.get_xlabel(), ax.get_ylabel(), ax.get_xscale()
    with pytest.raises(ValueError, match=r"ax: holds .*, and this is .*: use other"):
        draw(of, ax=ax, **other)
    assert (len(ax.lines), ax.get_xlabel(), ax.get_ylabel(), ax.get_xscale()) == before
    # cleared axes hold nothing
    ax.clear()
    draw(of, ax=ax, **other)


# --------------------------------------------------------------- dispersion


def curves(**columns) -> pd.DataFrame:
    table = {
        "wave": "rayleigh",
        "velocity_type": ["phase", "phase", "group", "group"],
        "mode": 0,
        "period": [10.0, 5.0, 5.0, 10.0],
        "velocity": [3500.0, 3000.0, 2800.0, np.nan],
    }
    return pd.DataFrame(table | columns)


def test_curves():
    ax = viz.dispersion(curves())
    group, phase = ax.lines
    np.testing.assert_allclose(group.get_xydata(), [[5, 2.8], [10, np.nan]])
    # (a line of one velocity would not be seen)
    assert group.get_marker() == "o" and group.get_markevery() == [0]
    assert phase.get_marker() == "None"
    np.testing.assert_allclose(phase.get_xydata(), [[5, 3], [10, 3.5]])
    assert legend(ax) == ["Rayleigh group mode 0", "Rayleigh phase mode 0"]
    assert group.get_linestyle() != phase.get_linestyle()
    assert ax.get_xscale() == "log"
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Period (s)", "Velocity (km/s)")


def test_a_gap_in_a_curve():
    """No line across a period without a velocity, and a point between two gaps."""
    velocity = [3000.0, np.nan, 3200.0, np.nan, 3400.0, 3500.0]
    table = {"wave": "love", "velocity_type": "phase", "period": np.arange(1.0, 7.0)}
    ax = viz.dispersion(pd.DataFrame(table | {"velocity": velocity}))
    (line,) = ax.lines
    np.testing.assert_allclose(line.get_ydata(), np.array(velocity) / 1000)
    assert line.get_markevery() == [0, 2]
    assert legend(ax) == ["Love phase"]


@pytest.mark.parametrize(
    ("mode", "says"), [(0, "0"), (0.0, "0"), ("0", "0"), ("fundamental", "fundamental")]
)
def test_a_mode_that_is_not_known(mode, says):
    """Its curve is drawn too, and the other is named as the table has it."""
    ax = viz.dispersion(curves(mode=[mode, mode, None, None]))
    assert len(ax.lines) == 2
    assert legend(ax) == ["Rayleigh group", f"Rayleigh phase mode {says}"]


def test_gaps_in_what_a_model_predicts():
    """Also of columns that hold missing values as pandas has them."""
    predicted = pd.array([3010, None, 3210], dtype="Int64")
    table = pd.DataFrame(
        {
            "wave": "love",
            "velocity_type": "phase",
            "period": [1.0, 2.0, 3.0],
            "velocity": np.array([3000.0, np.nan, 3200.0], dtype=object),
            "predicted": predicted,
        }
    )
    drawn, fitted = viz.dispersion(table).lines
    np.testing.assert_allclose(drawn.get_ydata(), [3.0, np.nan, 3.2])
    np.testing.assert_allclose(fitted.get_ydata(), [3.01, np.nan, 3.21])
    assert fitted.get_markevery() == [0, 2]


def test_curves_against_frequency():
    ax = viz.dispersion(curves(), against="frequency", units="m", label="made")
    np.testing.assert_allclose(ax.lines[1].get_xydata(), [[0.2, 3000], [0.1, 3500]])
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Frequency (Hz)", "Velocity (m/s)")
    assert legend(ax)[0] == "made, Rayleigh group mode 0"


def test_measured_curves():
    """Points with bars of one standard deviation, and what a model predicts."""
    one = curves(uncertainty=100.0, predicted=3100.0).query("velocity_type == 'phase'")
    ax = viz.dispersion(one, label="measured")
    assert legend(ax) == ["measured"]
    points, predicted = ax.lines
    assert points.get_linestyle() == "None" and points.get_marker() == "o"
    np.testing.assert_allclose(predicted.get_ydata(), [3.1, 3.1])
    (bars,) = ax.collections
    np.testing.assert_allclose(bars.get_segments()[0], [[5, 2.9], [5, 3.1]])


def test_what_seis_computes():
    """The table of a function of `seis.surface`, and labels that do not touch."""
    model = velocity.layered_model(
        [0.0, 2000.0], [4500.0, 5800.0], [2500.0, 3400.0], density=[2400.0, 2700.0]
    )
    table = surface.dispersion(model, np.geomspace(1.0, 60.0, 30), n_modes=2)
    ax = viz.dispersion(table)
    assert len(ax.lines) == 4
    ax.figure.canvas.draw()
    texts = [t for t in ax.get_xticklabels(which="both") if t.get_text()]
    left, right = ax.get_xlim()
    shown = [t for t in texts if left <= t.get_position()[0] <= right]
    assert {"1", "2", "5", "10", "20", "50"} == {t.get_text() for t in shown}
    boxes = sorted((t.get_window_extent() for t in shown), key=lambda box: box.x0)
    assert all(a.x1 < b.x0 for a, b in pairwise(boxes))


SPEEDS, HERTZ = np.arange(1000.0, 3000.0, 100.0), np.arange(1.0, 21.0)


def image(ridge=2000.0, name="frequency", labels=HERTZ, **attrs) -> seis.Patch:
    data = np.exp(-(((SPEEDS[:, None] - ridge) / 200) ** 2)) * np.ones(len(labels))
    coords = {"velocity": SPEEDS, name: labels}
    return seis.Patch(data, coords, ("velocity", name), {"coherence": True} | attrs)


def mesh(ax) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the cells of the image are, and what they hold."""
    (drawn,) = ax.collections
    corners = drawn.get_coordinates()
    x = (corners[0, 1:, 0] + corners[0, :-1, 0]) / 2
    y = (corners[1:, 0, 1] + corners[:-1, 0, 1]) / 2
    return x, y, drawn.get_array()


@pytest.mark.parametrize("against", ["frequency", "period"])
def test_an_image(against):
    ax = viz.dispersion(image(), against=against)
    x, y, data = mesh(ax)
    np.testing.assert_allclose(y[data.argmax(axis=0)], 2.0)
    span = [x.min(), x.max()]
    near = [1, 20] if against == "frequency" else [1 / 20, 1]
    np.testing.assert_allclose(span, near, rtol=0.35)
    assert ax.get_legend() is None


def test_an_image_of_shots_and_its_curve():
    """The mean of the shots, with the curve on top."""
    ax = viz.dispersion([image(1500.0), image(2500.0)], units="m")
    _, y, data = mesh(ax)
    np.testing.assert_allclose(data[np.isclose(y, 1500.0)], 0.5, atol=1e-6)
    under = ax.collections[0].get_zorder()
    viz.dispersion(curves(), units="m", ax=ax)
    assert all(line.get_zorder() > under for line in ax.lines)
    assert len(legend(ax)) == 2


def test_energy():
    """Relative to the largest at each period, and of one record."""
    periods = np.arange(5.0, 25.0)
    height = np.exp(-(((SPEEDS - 2000.0) / 200) ** 2))
    data = np.stack([height * period for period in periods])
    coords = {"record": [0, 1], "period": periods, "velocity": SPEEDS}
    energy = seis.Patch(np.stack([data, data]), coords, tuple(coords))
    _, _, drawn = mesh(viz.dispersion(energy.select(record=0, samples=True)))
    np.testing.assert_allclose(drawn.max(axis=0), 1)
    with pytest.raises(ValueError, match="image: must be of one record, got 2"):
        viz.dispersion(energy)


@pytest.mark.parametrize(
    ("result", "options", "message"),
    [
        (curves(), {"against": "wavelength"}, "against: must be 'period' or"),
        (curves(), {"units": "ft"}, "units: must be"),
        (curves(velocity=np.nan), {}, "curves: the table has no velocities"),
        (curves().drop(columns="wave"), {}, "missing columns|no column wave"),
        (curves().drop(columns="velocity"), {}, "missing columns|no column velocity"),
        (image(), {"label": "energy"}, "label: is for curves"),
    ],
)
def test_wrong_dispersion(result, options, message):
    with pytest.raises(ValueError, match=message):
        viz.dispersion(result, **options)


# ----------------------------------------------------------------- response


@pytest.fixture(scope="module")
def inventory():
    return seis.Inventory.from_obspy(obspy.read_inventory())


@pytest.fixture(scope="module")
def channel(inventory):
    return inventory.get_response("BW.RJOB..EHZ", "2009-08-24")


def test_a_response(channel):
    """From 1 mHz to half of 200 samples per second."""
    ax = viz.response(channel)
    f, amplitude = ax.lines[0].get_data()
    np.testing.assert_allclose([f[0], f[-1]], [0.001, 100])
    near = np.interp(channel.sensitivity_frequency, f, amplitude)
    assert near == pytest.approx(channel.sensitivity, rel=0.05)
    assert (ax.get_xscale(), ax.get_yscale()) == ("log", "log")
    assert ax.get_xlabel() == "Frequency (Hz)"
    assert ax.get_ylabel() == "Amplitude (counts per m/s)"
    assert legend(ax) == ["BW.RJOB..EHZ"]


@pytest.mark.parametrize(
    ("output", "unit"), [("acc", "m/s²"), ("DISP", "m"), ("DEF", "m/s")]
)
def test_the_unit_of_the_motion(channel, output, unit):
    ax = viz.response(channel, output=output, label="mine")
    want = np.abs(channel.spectrum(ax.lines[0].get_xdata(), output=output))
    np.testing.assert_allclose(ax.lines[0].get_ydata(), want)
    assert ax.get_ylabel() == f"Amplitude (counts per {unit})"
    assert legend(ax) == ["mine"]


@pytest.mark.parametrize(
    ("given", "per"), [("NM/S", "m/s"), ("cm/s**2", "m/s²"), ("PA", "PA")]
)
def test_the_unit_that_the_instrument_takes(given, per, tmp_path):
    """A response is of m, m/s or m/s², also where the metadata have nm/s."""
    inv = obspy.read_inventory().select(station="RJOB", channel="EHZ")
    for one in (
        channel for network in inv for station in network for channel in station
    ):
        one.response.response_stages[0].input_units = given
        one.response.instrument_sensitivity.input_units = given
    inv.write(tmp_path / "one.xml", "STATIONXML")
    of = seis.read_inventory(tmp_path / "one.xml")
    channel = of.get_response("BW.RJOB..EHZ", "2009-08-24")
    ax = viz.response(channel, output="DEF")
    assert ax.get_ylabel() == f"Amplitude (counts per {per})"
    motion = {"m/s": "VEL", "m/s²": "ACC"}.get(per, "DEF")
    want = np.abs(channel.spectrum(ax.lines[0].get_xdata(), output=motion))
    np.testing.assert_allclose(ax.lines[0].get_ydata(), want)


def test_the_phase(channel):
    """Without a line where it goes from -180 to 180 degrees."""
    ax = viz.response(channel, phase=True, frequency_min=0.01)
    f, phase = ax.lines[0].get_data()
    assert f[0] == pytest.approx(0.01)
    want = np.degrees(np.angle(channel.spectrum(f)))
    shown = np.isfinite(phase)
    np.testing.assert_allclose(phase[shown], want[shown])
    assert 0 < (~shown).sum() < 5
    assert ax.get_ylabel() == "Phase (°)"


def test_two_responses(channel, inventory):
    ax = viz.response(channel)
    viz.response(inventory.get_response("GR.FUR..LHZ", "2009-08-24"), ax=ax)
    a, b = ax.lines
    assert a.get_linestyle() != b.get_linestyle()
    np.testing.assert_allclose(b.get_xdata()[-1], 0.5)


def test_wrong_responses(channel, inventory):
    with pytest.raises(
        ValueError, match=r"frequency_min: must be below half .* 100 Hz"
    ):
        viz.response(channel, frequency_min=100.0)
    with pytest.raises(ValueError, match="frequency_min: must be finite and positive"):
        viz.response(channel, frequency_min=0.0)
    with pytest.raises(TypeError, match=r"response: .*get_response\(\), got Inventory"):
        viz.response(inventory)
