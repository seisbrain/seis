"""
`seis.Inventory`: its tables, selections, responses and files are those of the
inventory ObsPy reads from the same file.
"""

from __future__ import annotations

import copy
import math
import pickle
import re
import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from lxml import etree
from obspy import UTCDateTime
from stationxml_helpers import (
    FILES,
    RESPONSE,
    assert_same_channels,
    channel,
    document,
    has_response,
    infoset,
    network,
    read,
    station,
)

import seis.io as sio
from seis import core, examples
from seis.inventory import Inventory, Response, read_inventory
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
                "time_min": pd.Series(
                    [_date(s.start_date) for _, s in stations], dtype="datetime64[ns]"
                ),
                "time_max": pd.Series(
                    [_date(s.end_date) for _, s in stations], dtype="datetime64[ns]"
                ),
            }
        ),
    )
    assert_same_channels(inv, want)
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
        {"time": (UTCDateTime(2012, 1, 1), None)},
        {"time": (None, UTCDateTime(1995, 1, 1))},
        {"time": (UTCDateTime(2000, 1, 1), UTCDateTime(2005, 1, 1))},
        {"sampling_rate": 20},
        {"sampling_rate": 100.0005, "channel": "HH*"},
        {"latitude": (0, None)},
        {"latitude": (None, 40.5), "longitude": (0.0, None)},
    ]
    for net in want:
        for sta in net.stations[:2]:
            out += [{"station": sta.code.lower()}, {"latitude": (None, sta.latitude)}]
            for cha in sta.channels[:2]:
                out.append({"channel": cha.code, "longitude": (cha.longitude, None)})
                dates = [
                    d for d in (cha.start_date, cha.end_date) if _date(d) is not pd.NaT
                ]
                out += [{"time": d} for d in dates]
                out += [{"time": (d, d)} for d in dates]
    return out


def _at(want, time):
    """What an ObsPy inventory has at a time: the networks, stations and
    channels whose epochs contain it, start <= t < end."""
    out = copy.deepcopy(want)

    def keep(node) -> bool:
        start, end = node.start_date, node.end_date
        return (start is None or start <= time) and (end is None or time < end)

    for net in out:
        for sta in net:
            had = len(sta.channels)
            sta.channels = [c for c in sta if keep(c)]
            sta.keep = keep(sta) and (bool(sta.channels) or not had)
        had = len(net.stations)
        net.stations = [s for s in net if s.keep]
        net.keep = keep(net) and (bool(net.stations) or not had)
    out.networks = [n for n in out if n.keep]
    return out


def _obspys(conditions: dict) -> dict:
    """The conditions as ObsPy's ``select`` takes them."""
    out = {}
    for name, value in conditions.items():
        if name == "time":
            low, high = "starttime", "endtime"
        else:
            low, high = f"min{name}", f"max{name}"
        given = dict(
            zip((low, high), value, strict=True)
            if isinstance(value, tuple)
            else [(name, value)]
        )
        out |= {k: v for k, v in given.items() if v is not None}
    if "starttime" in out:  # (an epoch of ObsPy's holds its end)
        out["starttime"] += 1e-6
    return out


def test_select(pair):
    inv, want = pair
    for kwargs in _selections(want):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if isinstance(kwargs.get("time"), UTCDateTime):
                kept = _at(want, kwargs["time"])
            else:
                kept = want.select(**_obspys(kwargs))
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
    """The responses of the file and of ObsPy's inventory of it (compared with
    evalresp in test_inventory_response_spectrum.py)."""
    inv, want = pair
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        both = inv, Inventory.from_obspy(want)
    channels = [cha for net in want for sta in net for cha in sta]
    for i, (seed_id, cha) in enumerate(zip(_ids(inv), channels, strict=True)):
        if not has_response(cha.response) or seed_id.count(".") != 3:
            continue
        sens, given = cha.response.instrument_sensitivity, cha.response.response_stages
        numbered = sorted(given, key=lambda s: s.stage_sequence_number)
        whole = cha.response.instrument_polynomial or sens
        spectra = []
        for one in both:
            response = _only(one, i).get_response(seed_id)
            units = [
                getattr(numbered[k], name) if given else getattr(whole, name)
                for k, name in ((0, "input_units"), (-1, "output_units"))
            ]
            found = [response.input_units, response.output_units]
            assert found == [name or None for name in units]
            assert response.sensitivity == (sens and sens.value)
            assert response.sensitivity_frequency == (sens and sens.frequency)
            stages = response.stages
            assert stages.index.tolist() == [s.stage_sequence_number for s in given]
            for (_, row), stage in zip(stages.iterrows(), given, strict=True):
                _assert_stage(row, stage)
            spectra.append([_spectrum(response, o) for o in ("VEL", "DEF")])
        assert spectra[0] == spectra[1]


def _spectrum(response: Response, output: str):
    """The bytes of the spectrum, or the error."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            frequencies = np.geomspace(0.01, 5.0, 7)
            return response.spectrum(frequencies, output=output).tobytes()
        except ValueError as e:
            assert str(e).startswith(f"{response.seed_id}: ")
            return str(e)


#: The stages' columns that are named otherwise by ObsPy.
NAMES = {
    "gain": "stage_gain",
    "gain_frequency": "stage_gain_frequency",
    "input_sampling_rate": "decimation_input_sample_rate",
    "coefficients": "numerator",
    "denominators": "denominator",
}
KINDS = {
    "PolesZerosResponseStage": "poles_zeros",
    "CoefficientsTypeResponseStage": "coefficients",
    "ResponseListResponseStage": "response_list",
    "FIRResponseStage": "fir",
    "PolynomialResponseStage": "polynomial",
    "ResponseStage": "gain",
}


def _assert_stage(row: pd.Series, stage) -> None:
    """A row of `Response.stages` is what ObsPy has of the stage."""
    assert row["kind"] == KINDS[type(stage).__name__]
    for name in ("pz_transfer_function_type", "cf_transfer_function_type"):
        if hasattr(stage, name):
            assert row["transfer_function"] == getattr(stage, name)
    for name in ("symmetry", "input_units", "output_units"):
        value = getattr(stage, name, None)
        assert row[name] == value or (value is None and pd.isna(row[name]))
    for name in (
        *("gain", "gain_frequency", "input_sampling_rate", "decimation_factor"),
        *("decimation_offset", "decimation_delay", "decimation_correction"),
        *("normalization_factor", "normalization_frequency"),
    ):
        value = getattr(stage, NAMES.get(name, name), None)
        want = math.nan if value is None else float(value)
        np.testing.assert_equal(row[name], want)
    for name in ("zeros", "poles", "coefficients", "denominators"):
        if row["kind"] in ("fir", "polynomial"):
            values = _list(stage, name)
        else:
            values = _list(stage, NAMES.get(name, name))
        # (a real or imaginary -0.0 is read as 0.0)
        assert row[name].tolist() == [complex(v) for v in values]
    elements = _list(stage, "response_list_elements")
    for name in ("frequency", "amplitude", "phase"):
        values = [float(getattr(e, name)) for e in elements]
        assert row[f"list_{name}"].tolist() == values


def _list(stage, name: str) -> list:
    return getattr(stage, name, None) or []


def _only(inv: Inventory, i: int) -> Inventory:
    """Channel ``i`` of the inventory of a whole file."""
    return Inventory._of(inv._contents, inv._above(np.array([i])))


def test_stages_are_copies():
    response = read_inventory(TWO).get_response(SEED)
    stages = response.stages
    assert stages.loc[1, "kind"] == "poles_zeros"
    assert len(stages.loc[1, "coefficients"]) == 0
    stages.loc[1, "poles"][:] = 0.0
    assert response.stages.loc[1, "poles"].any()


def test_response_with_gains_only():
    """No overall sensitivity and no units: `DEF` is the product of gains."""
    gain = (
        '<Response><Stage number="{}"><StageGain><Value>{}</Value>'
        "<Frequency>1</Frequency></StageGain></Stage></Response>"
    )
    stages = gain.format(1, 4) + gain.format(2, 5)
    stages = stages.replace("</Response><Response>", "")
    response = read_inventory(_file(channel(inner=stages))).get_response(SEED)
    assert response.sensitivity is None
    assert response.sensitivity_frequency is None
    assert response.input_units is None
    assert response.stages["kind"].tolist() == ["gain", "gain"]
    assert response.stages["input_units"].isna().all()
    assert response.spectrum([1.0, 2.0], output="DEF").tolist() == [20.0, 20.0]


def test_immutable():
    inv = read_inventory(TWO)
    response = inv.get_response(SEED)
    for obj in (inv, response):
        with pytest.raises(AttributeError, match="immutable: cannot set 'x'"):
            obj.x = 1
        with pytest.raises(AttributeError, match="immutable: cannot delete"):
            del obj._parts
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
        inv.get_response(_ids(inv)[0])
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
    (network,) = Inventory.from_obspy(want[1]).to_obspy()
    assert network == want[1]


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
    with pytest.raises(ValueError, match="not in the inventory at 2009-01-01"):
        inv.get_coordinates(SEED, "2009-01-01")
    with pytest.raises(ValueError, match="2 responses; give a time"):
        inv.get_response(SEED)
    assert inv.get_response(SEED, "2011-01-01").seed_id == SEED
    position = {"latitude": 1.0, "longitude": 2.0, "elevation": 3.0, "depth": 0.0}
    inv = read_inventory(_file(first, second))
    assert inv.get_coordinates(SEED) == position
    # within `POSITION_TOLERANCE`: one position, the first
    near = second.replace("<Latitude>1<", "<Latitude>1.000001<")
    assert read_inventory(_file(first, near)).get_coordinates(SEED) == position


def test_an_epoch_does_not_hold_its_end():
    first = channel(start="2010-01-01T00:00:00", end="2012-01-01T00:00:00")
    second = channel(start="2012-01-01T00:00:00", end="2013-01-01T00:00:00")
    second = second.replace("<Latitude>1<", "<Latitude>11<")
    third = channel(start="2014-01-01T00:00:00", end="2015-01-01T00:00:00")
    inv = read_inventory(_file(first, second, third))
    later = inv.select(time=("2012-01-01", "2012-01-02"))
    assert later._kept[2].tolist() == [1]
    for time, row in {
        "2011-12-31T23:59:59.999999": 0,
        "2012-01-01": 1,
        "2012-12-31T23:59:59.999999": 1,
        "2014-01-01": 2,
    }.items():
        kept = inv.select(time=time)
        assert kept._kept[2].tolist() == [row]
        latitude = 11.0 if row == 1 else 1.0
        assert inv.get_coordinates(SEED, time)["latitude"] == latitude
        response = inv.get_response(SEED, time)
        assert response._inventory._kept[2].tolist() == [row]
    for time in ("2009-12-31T23:59:59", "2013-01-01", "2015-01-01"):
        assert not inv.select(time=time)
        for get in (inv.get_coordinates, inv.get_response):
            with pytest.raises(ValueError, match=f"not in the inventory at {time}"):
                get(SEED, time)
    # two epochs at a time: the first, with a warning
    both = read_inventory(_file(first, first))
    with pytest.warns(ResponseWarning, match="more than one matching") as caught:
        both.get_response(SEED, "2011-01-01")
    assert caught[0].filename == __file__


def test_the_day_a_sensor_is_replaced():
    """One answer from every function, that of the programs."""
    path = next(p for p in FILES if p.id == "IU_ANMO_BH.xml").values[0]
    inv, time = read_inventory(path), "2014-08-12T00:00:00"
    seed_id = "IU.ANMO.10.BHZ"
    lookup = core.stations.StationLookup(inv)
    now = lookup.open_at(pd.Timestamp(time).value)
    (depth,) = now.loc[now["channel"].eq("BHZ") & now["location"].eq("10"), "depth"]
    assert inv.get_coordinates(seed_id, time)["depth"] == depth == 31.4
    (selected,) = inv.select(location="10", channel="BHZ", time=time).channels["depth"]
    assert selected == depth
    later = inv.get_response(seed_id, "2014-08-12T00:00:01")
    assert inv.get_response(seed_id, time).sensitivity == later.sensitivity
    assert inv.get_response(seed_id, "2014-08-11").sensitivity > 10 * later.sensitivity


def test_epochs_of_networks_and_stations():
    """`select()` looks at them too, the rest at the channel's epoch alone."""
    old = network("XX", station("AAA", channel())).replace(
        'code="XX"', 'code="XX" endDate="2015-01-01T00:00:00"'
    )
    new = network("XX", station("AAA", channel(), start="2016-01-01"))
    new = new.replace("<Latitude>1<", "<Latitude>8<")
    data = document(old + new)
    inv, time = read_inventory(data), "2020-01-01"
    with pytest.raises(ValueError, match=f"at several positions at {time}"):
        inv.get_coordinates(SEED, time)
    with pytest.warns(ResponseWarning, match="more than one matching"):
        inv.get_response(SEED, time)
    open_then = inv.select(time=time)
    assert open_then.get_coordinates(SEED, time)["latitude"] == 8.0
    open_then.get_response(SEED, time)
    assert not read_inventory(document(old)).select(time=time)


def test_what_obspys_inventories_have_points_to_the_tables():
    inv = read_inventory(document(network("XX", station("AAA", channel()))))
    way = r"inventory\.stations and inventory\.channels, and inventory\.to_obspy\(\)"
    for name in ("networks", "plot", "get_contents"):
        with pytest.raises(AttributeError, match=f"no '{name}': .*{way}"):
            getattr(inv, name)
        assert not hasattr(inv, name)
    with pytest.raises(AttributeError, match="'Inventory' object has no attribute 'x'"):
        inv.x  # noqa: B018
    with pytest.raises(TypeError, match=way):
        inv[0]
    with pytest.raises(TypeError, match=way):
        list(inv)
    assert copy.copy(inv) == copy.deepcopy(inv) == pickle.loads(pickle.dumps(inv))


def test_dates_outside_int64():
    """Epochs to 2599 or 9999 are open in the tables, those that end before
    1677 match no time."""
    old = channel(start="1500-01-01T00:00:00", end="1600-01-01T00:00:00")
    late = channel(start="2010-01-01T00:00:00", end="2599-12-31T23:59:59")
    future = channel(start="2500-01-01T00:00:00")
    inv = read_inventory(_file(old, late, future))
    assert inv.channels["time_max"].isna().all()
    assert inv.channels["time_min"].isna().tolist() == [True, False, True]
    assert inv.select(time=("2020-01-01", None))._kept[2].tolist() == [1, 2]
    assert inv.select(time=(None, "2005-01-01"))._kept[2].tolist() == [0]
    for year, kept in {1400: [], 1550: [0], 2020: [1], 2300: [1], 2700: [2]}.items():
        texts = f"{year}-01-01", np.datetime64(f"{year}-01-01"), UTCDateTime(year, 1, 1)
        for time in texts:
            assert inv.select(time=time)._kept[2].tolist() == kept


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"network": 1}, TypeError, "network: must be a str, got int"),
        ({"time": pd.NaT}, ValueError, "time: must be a time, got NaT"),
        ({"time": ("soon", None)}, ValueError, "cannot read 'soon' as a time"),
        ({"time": (-math.inf, None)}, ValueError, r"time: must be within .*-inf"),
        (
            {"time": (None, -(10**11))},
            ValueError,
            r"time: must be within \d+ s of 1970",
        ),
        ({"time": math.nan}, ValueError, "time: must be a time, got nan"),
        ({"latitude": (91, None)}, ValueError, "latitude: must be within ±90 degrees"),
        ({"longitude": (None, math.nan)}, ValueError, "longitude: must be within ±360"),
        ({"latitude": 45.0}, ValueError, "latitude: must be a pair of the first"),
        ({"time": ("2010-01-01",)}, ValueError, "time: must be a pair of the first"),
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
        some = inv.select(longitude=(west, east))
        return some.stations["station"].tolist()

    assert kept(170, -170) == ["EAST", "WEST", "LINE"]
    assert kept(170, 190) == ["EAST", "WEST", "LINE"]
    assert kept(-185, -170) == ["EAST", "WEST", "LINE"]
    assert kept(-170, 170) == ["FAR", "SEA"]
    assert kept(-180, 180) == list(places)
    assert kept(-180, -100) == ["WEST", "LINE", "SEA"]
    assert kept(-100, None) == ["EAST", "LINE", "FAR", "SEA"]
    assert kept(None, -100) == ["WEST", "LINE", "SEA"]


def test_wrong_calls():
    inv = read_inventory(TWO)
    for seed_id in ("XX.AAA", None):
        with pytest.raises(ValueError, match="seed_id: must be network"):
            inv.get_coordinates(seed_id)
    with pytest.raises(ValueError, match="EHZ: not in the inventory"):
        inv.get_response("XX.AAA.00.EHZ")
    with pytest.raises(ValueError, match="HHZ: not in the inventory"):
        inv.select(channel="HHN").get_coordinates(SEED)
    with pytest.raises(ValueError, match="frequencies: must be one-dimensional"):
        inv.get_response(SEED).spectrum([[1.0]])
    with pytest.raises(ValueError, match="output"):
        inv.get_response(SEED).spectrum([1.0], output="JERK")


def test_made_by_functions_only():
    for make in (Inventory, Response):
        with pytest.raises(TypeError, match="made by"):
            make(read_inventory(TWO)._contents)
    with pytest.raises(TypeError, match="stations: must be a DataFrame, got Inventory"):
        Inventory.from_table(read_inventory(TWO))


def test_truth_and_equality():
    inv = read_inventory(TWO)
    assert inv
    assert not inv.select(network="Q")
    same = read_inventory(TWO)
    assert inv == inv and inv == same and hash(inv) == hash(same)
    assert inv.select(channel="HHZ") != inv
    assert inv.select(channel="HHZ") == same.select(channel="*Z")
    assert inv != TWO
    bare = read_inventory(document(network("XX", station("AAA", ""))))
    assert bare and bare.channels.empty


def test_from_the_tables_of_an_inventory():
    """The columns `channels` and `stations` have beside those of a channel
    table are written, in the rows they are in."""
    path = next(p for p in FILES if p.id == "IU_ANMO_BH.xml").values[0]
    inv = read_inventory(path)
    made = Inventory.from_table(inv.channels.iloc[::-1])
    want = inv.channels.iloc[::-1].reset_index(drop=True)
    for column in ("azimuth", "dip", "sampling_rate", "location", "time_min"):
        pd.testing.assert_series_equal(made.channels[column], want[column])
    stations = Inventory.from_table(inv.stations)
    pd.testing.assert_frame_equal(stations.stations, inv.stations)
    some = inv.channels.astype({"azimuth": object}).assign(site=None)
    some.loc[0, "azimuth"] = None
    made = Inventory.from_table(some)
    assert made.channels["azimuth"].isna().tolist()[:2] == [True, False]
    assert set(made.stations["site"]) == {""}
    with pytest.raises(ValueError, match=r"the azimuth of IU\.ANMO.* from 0 to 360"):
        Inventory.from_table(inv.channels.assign(azimuth=-5.0))


def test_written_by_seis_io(tmp_path):
    inv = read_inventory(TWO)
    sio.write_stations(inv, tmp_path / "a.xml")
    assert (tmp_path / "a.xml").read_bytes() == inv._text()
    sio.write_stations(inv, tmp_path / "a.txt", file_format="STATIONTXT")
    sio.write_stations(inv.to_obspy(), tmp_path / "b.txt", file_format="STATIONTXT")
    assert (tmp_path / "a.txt").read_text() == (tmp_path / "b.txt").read_text()


def test_gains_of_polynomial_stages():
    """ObsPy's writer leaves them out; every way to the response has them."""
    path = "Modified_IRIS_response_level_station.xml"
    path = next(p for p in FILES if p.id == path).values[0]
    seed_id, text = "IU.ANMO.10.VM1", path.read_text("utf-8")
    utf_16 = re.sub(r'encoding="[^"]*"', 'encoding="UTF-16"', text, count=1)
    assert utf_16 != text
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for inv in (
            read_inventory(path),
            Inventory.from_obspy(read(path.read_bytes())),
            read_inventory(utf_16.encode("utf-16")),
        ):
            times = inv.channels.loc[inv.channels["channel"] == "VM1", "time_min"]
            response = inv.get_response(seed_id, times.iloc[0])
            (value,) = response.spectrum([1.0], output="DEF")
            assert value == pytest.approx(987650)
    assert not [w for w in caught if "not allowed for Polynomial" in str(w.message)]


def test_values_obspy_warns_of(tmp_path):
    """Identifiers that are no URIs, and codes and e-mails outside ASCII."""
    contact = (
        "<Operator><Agency>A</Agency><Contact><Email>ä@b.de</Email></Contact>"
        "</Operator>"
    )
    text = TWO.decode()
    for old, new, code in (
        ('code="HHZ"', 'code="HHZ" sourceID="XX_AAA_00_HHZ"', "AAA"),
        ('code="AAA"', 'code="ÄAA"', "ÄAA"),
        ("</Site>", f"</Site>{contact}", "AAA"),
    ):
        changed = text.replace(old, new, 1)
        assert changed != text
        path = tmp_path / "file.xml"
        path.write_text(changed, encoding="utf-8")
        inv = read_inventory(path)
        assert inv._text().decode().count(new) == 1
        assert inv.stations["station"].tolist() == [code]
        assert sio.read_stations(path)["station"].tolist() == [code, code]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert Inventory.from_obspy(read(path.read_bytes())).stations.equals(
                inv.stations
            )


def test_files_left_to_obspy(tmp_path, monkeypatch):
    want = obspy.read_inventory()
    want.write(tmp_path / "stations.txt", format="STATIONTXT")
    named = read_inventory(tmp_path / "stations.txt", file_format="STATIONTXT")
    found = read_inventory(tmp_path / "stations.txt")
    pd.testing.assert_frame_equal(named.stations, found.stations)
    assert set(named.stations["station"]) == {s.code for n in want for s in n}
    latin = TWO.replace(b"UTF-8", b"latin-1").replace(b"utf-8", b"latin-1")
    assert latin != TWO
    assert _ids(read_inventory(latin)) == _ids(read_inventory(TWO))
    with pytest.raises(ValueError, match="not readable as SC3ML"):
        read_inventory(TWO, file_format="SC3ML")
    monkeypatch.setattr("seis.io._obspy.installed", lambda: False)
    with pytest.raises(ValueError, match=r"not StationXML, which .*not installed"):
        read_inventory(TWO, file_format="SC3ML")
    with pytest.raises(ValueError, match=r"stations.txt: not StationXML.*not inst"):
        read_inventory(tmp_path / "stations.txt")
    with pytest.raises(ValueError, match=r"<bytes>: unsupported .*not installed"):
        read_inventory(latin.replace(b"latin-1", b"cp1252"))


@pytest.mark.parametrize("read_file", [read_inventory, sio.read_stations])
def test_files_that_cannot_be_read(tmp_path, read_file):
    """A ``ValueError`` with the file and the reason, seis's own where ObsPy
    would not read it either."""
    path = tmp_path / "file.xml"
    for data, reason in (
        (TWO[:-30], "malformed XML"),
        (TWO.replace(b"<Latitude>1<", b"<Latitude>91<", 1), "out of bounds"),
        (TWO.replace(b"<Latitude>1</Latitude>", b"", 1), "without Latitude"),
        (TWO.replace(b"<Latitude>1<", b"<Latitude>N/A<", 1), "not readable as"),
    ):
        assert data != TWO
        path.write_bytes(data)
        with pytest.raises(ValueError, match=f"file.xml: .*{reason}") as error:
            read_file(path)
        assert "not installed" not in str(error.value)
    with pytest.raises(ValueError, match=r"file.xml: not readable as NONE|unknown"):
        read_file(path, "NONE")


def test_responses_that_cannot_be_evaluated():
    """The channel, what it lacks, and what there is instead."""
    sensitivity = RESPONSE.partition("<Stage")[0] + "</Response>"
    for inner, reason in (
        (sensitivity, "an overall sensitivity and no stages: remove_sens"),
        ("<Response/>", None),
    ):
        inv = read_inventory(_file(channel(inner=inner)))
        assert inv.channels["has_response"].tolist() == [reason is not None]
        if reason is None:
            with pytest.raises(ValueError, match=f"{SEED}: no response in the inv"):
                inv.get_response(SEED)
        else:
            assert inv.get_response(SEED).sensitivity == 10000.0
            with pytest.raises(ValueError, match=f"{SEED}: the response has {reason}"):
                inv.get_response(SEED).spectrum([1.0])


def test_every_end_of_many_epochs():
    """`_at()`'s rule for random epochs of few codes, also empty and reversed
    ones, at every time they start or end."""
    rng = np.random.default_rng(4)
    for _ in range(40):
        days = np.sort(rng.integers(1, 9, size=(6, 2)), axis=1)
        days[rng.random(6) < 0.2] = 5
        epochs = [
            channel(
                str(rng.choice(["HHZ", "HHN"])),
                start=f"2010-01-0{a}T00:00:00",
                end=None if rng.random() < 0.2 else f"2010-01-0{b}T00:00:00",
            )
            for a, b in days
        ]
        data = _file(*epochs)
        inv, want = read_inventory(data), read(data)
        for day in range(1, 10):
            time = UTCDateTime(2010, 1, day)
            kept = [c for net in _at(want, time) for s in net for c in s]
            rows = inv.select(time=time).channels
            assert rows["channel"].tolist() == [c.code for c in kept]
            starts = [pd.Timestamp(c.start_date._ns) for c in kept]
            assert rows["time_min"].tolist() == starts
