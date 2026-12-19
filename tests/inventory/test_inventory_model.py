"""
The inventory without ObsPy (`seis.inventory._model`): its tables, selections,
responses and files are those of the inventory ObsPy reads from the same file.
"""

from __future__ import annotations

import copy
import io
import math
import pickle
import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from lxml import etree
from obspy import UTCDateTime
from stationxml_helpers import FILES, channel, document, infoset, network, read, station

import seis
from seis import core, examples
from seis.inventory import _model, response_spectrum
from seis.inventory._model import Inventory, read_inventory
from seis.warnings import ResponseWarning

SEED = "XX.AAA.00.HHZ"


def _file(*channels: str) -> bytes:
    """A file of one station with these channels, open since ever."""
    data = document(network("XX", station("AAA", "".join(channels))))
    return data.replace(b' startDate="2000-01-01T00:00:00"', b"")


TWO = _file(channel("HHZ"), channel("HHN"))


@pytest.fixture(scope="module", params=FILES)
def pair(request):
    """The inventory of a file, and ObsPy's."""
    data = request.param.read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read_inventory(data), read(data)


def _ids(inv: Inventory) -> list[str]:
    codes = inv.channels[["network", "station", "location", "channel"]]
    return [".".join(row) for row in codes.itertuples(index=False)]


def _obspy_ids(inv) -> list[str]:
    return [
        f"{net.code}.{sta.code}.{cha.location_code}.{cha.code}"
        for net in inv
        for sta in net
        for cha in sta
    ]


def _date(time) -> pd.Timestamp:
    inside = time is not None and 1678 < time.year < 2262
    return pd.Timestamp(time._ns) if inside else pd.NaT


def test_tables(pair):
    inv, want = pair
    stations = [(net, sta) for net in want for sta in net]
    pd.testing.assert_frame_equal(
        inv.stations,
        pd.DataFrame(
            {
                "network": pd.Series([n.code for n, _ in stations], dtype="str"),
                "station": pd.Series([s.code for _, s in stations], dtype="str"),
                "site": pd.Series(
                    [s.site.name if s.site else None for _, s in stations], dtype="str"
                ),
                "latitude": [float(s.latitude) for _, s in stations],
                "longitude": [float(s.longitude) for _, s in stations],
                "elevation": [float(s.elevation) for _, s in stations],
                "start_date": pd.Series(
                    [_date(s.start_date) for _, s in stations], dtype="datetime64[ns]"
                ),
                "end_date": pd.Series(
                    [_date(s.end_date) for _, s in stations], dtype="datetime64[ns]"
                ),
            }
        ),
    )
    channels = [cha for _, sta in stations for cha in sta]
    got = inv.channels
    assert _ids(inv) == _obspy_ids(want)
    names = ["latitude", "longitude", "elevation", "depth", "azimuth", "dip"]
    for name, attribute in [*zip(names, names, strict=True),
                            ("sampling_rate", "sample_rate")]:  # fmt: skip
        values = [getattr(c, attribute) for c in channels]
        values = [math.nan if v is None else float(v) for v in values]
        np.testing.assert_array_equal(got[name], np.array(values, dtype=float))
    for name in ("start_date", "end_date"):
        times = [_date(getattr(c, name)) for c in channels]
        pd.testing.assert_series_equal(
            got[name], pd.Series(times, dtype="datetime64[ns]", name=name)
        )
    assert got["has_response"].tolist() == [c.response is not None for c in channels]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pd.testing.assert_frame_equal(core.channel_table(inv), core.channel_table(want))


def _selections(want) -> list[dict]:
    """Conditions that keep some of an inventory and leave some out."""
    out: list[dict] = [
        {"network": "*"},
        {"channel": "bh?"},
        {"channel": "*[ZN]", "location": "00"},
        {"location": ""},
        {"station": "A*"},
        {"network": "none"},
        {"time": UTCDateTime(2010, 1, 1)},
        {"starttime": UTCDateTime(2012, 1, 1)},
        {"endtime": UTCDateTime(1995, 1, 1)},
        {"starttime": UTCDateTime(2000, 1, 1), "endtime": UTCDateTime(2005, 1, 1)},
        {"sampling_rate": 20},
        {"sampling_rate": 100.0005, "channel": "HH*"},
        {"minlatitude": 0},
        {"maxlatitude": 40.5, "minlongitude": 0.0},
    ]
    for net in want:
        for sta in net.stations[:2]:
            out += [{"station": sta.code.lower()}, {"maxlatitude": sta.latitude}]
            for cha in sta.channels[:2]:
                out.append({"channel": cha.code, "minlongitude": cha.longitude})
                dates = [
                    d for d in (cha.start_date, cha.end_date) if _date(d) is not pd.NaT
                ]
                out += [{"time": d} for d in dates]
                out += [{"starttime": d, "endtime": d} for d in dates]
    return out


def test_select(pair):
    inv, want = pair
    for kwargs in _selections(want):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kept = want.select(**kwargs)
        got = inv.select(**kwargs)
        assert _ids(got) == _obspy_ids(kept), kwargs
        stations = [s.code for net in kept for s in net]
        assert got.stations["station"].tolist() == stations
        assert len(got._kept[0]) == len(kept)
    # a selection of a selection
    twice = inv.select(channel="*Z").select(location="")
    assert _ids(twice) == _ids(inv.select(channel="*Z", location=""))


def test_files(pair, tmp_path):
    inv, want = pair
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert inv.to_obspy() == want
        assert type(inv.to_obspy()) is obspy.Inventory
        inv.write(tmp_path / "all.xml.gz")
        again = read_inventory(tmp_path / "all.xml.gz")
    pd.testing.assert_frame_equal(again.channels, inv.channels)
    assert infoset(etree.fromstring(again._text())) == infoset(
        etree.fromstring(inv._text())
    )
    part = pickle.loads(pickle.dumps(inv.select(channel="*Z")))
    pd.testing.assert_frame_equal(part.channels, inv.select(channel="*Z").channels)
    assert part._text() == inv.select(channel="*Z")._text()


def test_responses(pair):
    inv, want = pair
    frequencies = np.geomspace(0.01, 5.0, 7)
    channels = [cha for net in want for sta in net for cha in sta]
    for i, (seed_id, cha) in enumerate(zip(_ids(inv), channels, strict=True)):
        if cha.response is None or seed_id.count(".") != 3:
            continue
        one = Inventory(inv._contents, tuple(_row(inv, i)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            response = one.response(seed_id)
            try:
                spectrum = response_spectrum(cha.response, frequencies)
            except ValueError as e:
                with pytest.raises(ValueError) as error:
                    response.spectrum(frequencies)
                assert str(error.value).partition(": ")[2] == str(e).partition(": ")[2]
            else:
                np.testing.assert_array_equal(response.spectrum(frequencies), spectrum)
        sens = cha.response.instrument_sensitivity
        value = None if sens is None else sens.value
        assert response.sensitivity == value
        if value is not None:
            assert response.sensitivity_frequency == (sens.frequency or 0.0)
        stages, given = response.stages, cha.response.response_stages
        assert stages.index.tolist() == [s.stage_sequence_number for s in given]
        for (_, row), stage in zip(stages.iterrows(), given, strict=True):
            assert row["kind"] == _kind(stage)
            assert row["zeros"].tolist() == [complex(z) for z in _list(stage, "zeros")]
            assert row["poles"].tolist() == [complex(p) for p in _list(stage, "poles")]
            has_gain = None not in (stage.stage_gain, stage.stage_gain_frequency)
            gain = stage.stage_gain if has_gain else math.nan
            np.testing.assert_equal(row["gain"], float(gain))


KINDS = {
    "LAPLACE (RADIANS/SECOND)": "poles and zeros, rad/s",
    "LAPLACE (HERTZ)": "poles and zeros, Hz",
    "DIGITAL (Z-TRANSFORM)": "poles and zeros, digital",
    "ANALOG (RADIANS/SECOND)": "coefficients, rad/s",
    "ANALOG (HERTZ)": "coefficients, Hz",
    "DIGITAL": "coefficients, digital",
    "NONE": "FIR",
    "ODD": "FIR, odd symmetry",
    "EVEN": "FIR, even symmetry",
    "ResponseListResponseStage": "response list",
    "PolynomialResponseStage": "polynomial",
    "ResponseStage": "gain",
}


def _kind(stage) -> str:
    """The kind of an ObsPy stage, as `Response.stages` names it."""
    names = ("pz_transfer_function_type", "cf_transfer_function_type", "symmetry")
    types = [t for t in (getattr(stage, n, None) for n in names) if t is not None]
    return KINDS[types[0] if types else type(stage).__name__]


def _list(stage, name: str) -> list:
    return getattr(stage, name, None) or []


def _row(inv: Inventory, i: int):
    """Channel ``i`` of an inventory of a whole file, as rows kept."""
    frames = inv._contents.frames
    station = frames["channels"]["station_row"].to_numpy()[[i]]
    yield frames["stations"]["network_row"].to_numpy()[station]
    yield station
    yield np.array([i])


def test_stages():
    stages = read_inventory(TWO).response(SEED).stages
    assert stages.loc[1, "kind"] == "poles and zeros, rad/s"
    assert list(KINDS.values()) == [*_model._STAGE_KINDS[1:], "gain"]
    assert len(stages.loc[1, "coefficients"]) == 0
    for name in ("poles", "coefficients", "list_phase"):
        for values in stages[name]:
            assert not values.flags.writeable


def test_response_with_gains_only():
    """No overall sensitivity and no units: `DEF` is the product of gains."""
    gain = (
        '<Response><Stage number="{}"><StageGain><Value>{}</Value>'
        "<Frequency>1</Frequency></StageGain></Stage></Response>"
    )
    stages = gain.format(1, 4) + gain.format(2, 5)
    stages = stages.replace("</Response><Response>", "")
    response = read_inventory(_file(channel(inner=stages))).response(SEED)
    assert response.sensitivity is None
    assert response.sensitivity_frequency is None
    assert response.input_units is None
    assert response.stages["kind"].tolist() == ["gain", "gain"]
    assert response.stages["input_units"].isna().all()
    assert response.spectrum([1.0, 2.0], output="DEF").tolist() == [20.0, 20.0]


def test_immutable():
    inv = read_inventory(TWO)
    response = inv.response(SEED)
    for obj in (inv, response):
        with pytest.raises(AttributeError, match="immutable: cannot set 'x'"):
            obj.x = 1
        with pytest.raises(AttributeError, match="immutable: cannot delete"):
            del obj._columns
        assert copy.copy(obj) is obj
        assert copy.deepcopy(obj) is obj
    text = inv._text()
    inv.channels.loc[:, "latitude"] = 0.0
    inv.stations["station"] = "B"
    inv.stations.loc[:, "latitude"] = 0.0
    assert inv.channels["latitude"].ne(0.0).all()
    assert inv.stations["latitude"].ne(0.0).all()
    assert inv.stations["station"].tolist() == ["AAA"]
    assert inv._text() == text
    same = pickle.loads(pickle.dumps(response))
    pd.testing.assert_frame_equal(same.stages, response.stages)
    assert repr(same) == repr(response)
    assert repr(response).startswith(f"<Response of {SEED}: ")
    assert repr(inv) == "<Inventory: 1 network, 1 station, 2 channels>"
    assert repr(inv.select(station="B")) == (
        "<Inventory: 0 networks, 0 stations, 0 channels>"
    )


def test_programs_and_tables():
    ex = examples.load()
    table = core.channel_table(ex.inventory)
    inv = Inventory.from_table(table)
    pd.testing.assert_frame_equal(core.channel_table(inv), table)
    assert not inv.channels["has_response"].any()
    with pytest.raises(ValueError, match="no response in the inventory"):
        inv.response(_ids(inv)[0])
    stations = table.drop_duplicates(["network", "station"])
    stations = stations.drop(columns=["location", "channel", "depth"])
    alone = Inventory.from_table(stations)
    assert alone.channels.empty
    assert len(alone.stations) == len(stations)
    joined = core.select.join_stations(core.to_tables(ex.catalog).picks, inv)
    pd.testing.assert_frame_equal(
        joined, core.select.join_stations(core.to_tables(ex.catalog).picks, table)
    )


def test_from_obspy():
    want = obspy.read_inventory()
    before = copy.deepcopy(want)
    inv = Inventory.from_obspy(want)
    assert want == before
    assert _ids(inv) == _obspy_ids(want)
    got = inv.to_obspy()
    assert got[0][0][0].response == want[0][0][0].response
    # a lazy inventory of seis gives its text
    lazy = seis.read_inventory(io.BytesIO(TWO))
    assert Inventory.from_obspy(lazy)._text() == read_inventory(TWO)._text()


def test_epochs():
    first = channel(start="2010-01-01T00:00:00", end="2012-01-01T00:00:00")
    second = channel(start="2012-01-01T00:00:00")
    moved = second.replace("<Latitude>1<", "<Latitude>11<")
    inv = read_inventory(_file(first, moved))
    with pytest.raises(ValueError, match="at several positions; give a time"):
        inv.get_coordinates(SEED)
    assert inv.get_coordinates(SEED, "2011-01-01")["latitude"] == 1.0
    assert inv.get_coordinates(SEED, np.datetime64("2020-01-01"))["latitude"] == 11.0
    assert inv.get_coordinates(SEED, UTCDateTime(2020, 1, 1))["latitude"] == 11.0
    with pytest.raises(ValueError, match="several positions at 2012-01-01"):
        inv.get_coordinates(SEED, "2012-01-01")
    with pytest.raises(ValueError, match="not in the inventory at 2009-01-01"):
        inv.get_coordinates(SEED, "2009-01-01")
    with pytest.raises(ValueError, match="2 responses; give a time"):
        inv.response(SEED)
    assert inv.response(SEED, "2011-01-01").seed_id == SEED
    with pytest.warns(ResponseWarning, match="more than one matching") as caught:
        inv.response(SEED, "2012-01-01")
    assert caught[0].filename == __file__
    position = {"latitude": 1.0, "longitude": 2.0, "elevation": 3.0, "depth": 0.0}
    assert read_inventory(_file(first, second)).get_coordinates(SEED) == position


def test_epochs_of_networks_and_stations():
    """Positions are those of the networks and stations open at the time,
    responses those of the channel's own epoch, as ``remove_response`` takes
    them (both as ObsPy)."""
    old = network("XX", station("AAA", channel())).replace(
        'code="XX"', 'code="XX" endDate="2015-01-01T00:00:00"'
    )
    new = network("XX", station("AAA", channel(), start="2016-01-01"))
    new = new.replace("<Latitude>1<", "<Latitude>8<")
    data = document(old + new)
    inv, want, time = read_inventory(data), read(data), "2020-01-01"
    position = inv.get_coordinates(SEED, time)
    assert position["latitude"] == 8.0
    assert (
        position["latitude"]
        == want.get_coordinates(SEED, UTCDateTime(time))["latitude"]
    )
    assert inv.select(time=time).get_coordinates(SEED) == position
    closed = read_inventory(document(old))
    with pytest.raises(ValueError, match="not in the inventory at 2020-01-01"):
        closed.get_coordinates(SEED, time)
    assert closed.response(SEED, time).sensitivity == 10000.0
    with pytest.raises(ValueError, match="no response in the inventory at 2001"):
        closed.response(SEED, "2001-01-01")


def test_dates_outside_int64():
    """Epochs to 2599 or 9999 are open in the tables, those that end before
    1677 match no time."""
    old = channel(start="1500-01-01T00:00:00", end="1600-01-01T00:00:00")
    late = channel(start="2010-01-01T00:00:00", end="2599-12-31T23:59:59")
    future = channel(start="2500-01-01T00:00:00")
    inv = read_inventory(_file(old, late, future))
    assert inv.channels["end_date"].isna().all()
    assert inv.channels["start_date"].isna().tolist() == [True, False, True]
    assert inv.select(starttime="2020-01-01")._kept[2].tolist() == [1, 2]
    assert inv.select(endtime="2005-01-01")._kept[2].tolist() == [0]
    for year, kept in {1400: [], 1550: [0], 2020: [1], 2300: [1], 2700: [2]}.items():
        texts = f"{year}-01-01", np.datetime64(f"{year}-01-01"), UTCDateTime(year, 1, 1)
        for time in texts:
            assert inv.select(time=time)._kept[2].tolist() == kept


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"network": 1}, TypeError, "network: must be a str, not int"),
        ({"time": pd.NaT}, ValueError, "time: must be a time, got NaT"),
        ({"starttime": "soon"}, ValueError, "cannot read 'soon' as a time"),
        ({"minlatitude": 91}, ValueError, "minlatitude: must be within ±90 degrees"),
        ({"maxlongitude": math.nan}, ValueError, "maxlongitude: must be within ±360"),
    ],
)
def test_wrong_conditions(kwargs, error, message):
    with pytest.raises(error, match=message):
        read_inventory(TWO).select(**kwargs)


def test_area_over_the_date_line():
    """(ObsPy's ``select`` raises for these areas.)"""
    places = {"EAST": 175.0, "WEST": -175.0, "LINE": 180.0, "FAR": 0.0, "SEA": -100.0}
    inv = Inventory.from_table(
        pd.DataFrame(
            {
                "network": "XX",
                "station": list(places),
                "latitude": 0.0,
                "longitude": list(places.values()),
                "elevation": 0.0,
            }
        )
    )

    def kept(west, east) -> list[str]:
        some = inv.select(minlongitude=west, maxlongitude=east)
        return some.stations["station"].tolist()

    assert kept(170, -170) == ["EAST", "WEST", "LINE"]
    assert kept(170, 190) == ["EAST", "WEST", "LINE"]
    assert kept(-185, -170) == ["EAST", "WEST", "LINE"]
    assert kept(-170, 170) == ["FAR", "SEA"]
    assert kept(-180, 180) == list(places)
    assert kept(-180, -100) == ["WEST", "LINE", "SEA"]


def test_wrong_calls():
    inv = read_inventory(TWO)
    for seed_id in ("XX.AAA", None):
        with pytest.raises(ValueError, match="seed_id: must be network"):
            inv.get_coordinates(seed_id)
    with pytest.raises(ValueError, match="EHZ: not in the inventory"):
        inv.response("XX.AAA.00.EHZ")
    with pytest.raises(ValueError, match="HHZ: not in the inventory"):
        inv.select(channel="HHN").get_coordinates(SEED)
    with pytest.raises(ValueError, match="frequencies must be one-dimensional"):
        inv.response(SEED).spectrum([[1.0]])
    with pytest.raises(ValueError, match="output"):
        inv.response(SEED).spectrum([1.0], output="JERK")


def test_files_left_to_obspy(tmp_path, monkeypatch):
    want = obspy.read_inventory()
    want.write(tmp_path / "stations.txt", format="STATIONTXT")
    named = read_inventory(tmp_path / "stations.txt", format="STATIONTXT")
    found = read_inventory(tmp_path / "stations.txt")
    pd.testing.assert_frame_equal(named.stations, found.stations)
    assert set(named.stations["station"]) == {s.code for n in want for s in n}
    latin = TWO.replace(b"UTF-8", b"latin-1").replace(b"utf-8", b"latin-1")
    assert latin != TWO
    assert _ids(read_inventory(latin)) == _ids(read_inventory(TWO))
    with pytest.raises(ValueError, match="not readable as SC3ML"):
        read_inventory(TWO, format="SC3ML")
    monkeypatch.setattr("seis.io._obspy.installed", lambda: False)
    with pytest.raises(ValueError, match="seis reads StationXML, not SC3ML"):
        read_inventory(TWO, format="SC3ML")
    with pytest.raises(ValueError, match="ObsPy, which is not installed"):
        read_inventory(tmp_path / "stations.txt")


def test_response_left_to_obspy(monkeypatch):
    path = next(p for p in FILES if p.id == "polynomial_response.xml").values[0]
    inv = read_inventory(path)
    (seed_id,) = _ids(inv)
    assert inv.response(seed_id).stages["kind"].iloc[0] == "polynomial"
    monkeypatch.setattr("seis.io._obspy.installed", lambda: False)
    with pytest.raises(ValueError, match=f"{seed_id}: seis does not read its resp"):
        inv.response(seed_id)
