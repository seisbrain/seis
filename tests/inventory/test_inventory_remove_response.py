"""`remove_response` and `remove_sensitivity` of `seis.Patch` and `seis.Spool`
against ObsPy: bundled data, every parameter, polynomials, response lookup,
warnings and the deliberate differences."""

from __future__ import annotations

import itertools
import pickle
import warnings
from pathlib import Path

import numpy as np
import obspy
import pytest
from inventory_helpers import (
    T0,
    _require_data,
    corpus_files,
    digitizer,
    fir,
    gain,
    inventory_of,
    obspy_data,
    polynomial,
    pz,
    response,
    response_list,
    seis_response,
    seismometer,
    stream_of,
)
from obspy import UTCDateTime, read, read_inventory
from stationxml_helpers import FILES

import seis
from seis.warnings import ResponseWarning

METHODS = ("remove_response", "remove_sensitivity")

PAIRS = {
    "IU.ULN LH1": (
        "core/tests/data/IU_ULN_00_LH1_2015-07-18T02.mseed",
        "core/tests/data/IU_ULN_00_LH1.xml",
    ),
    "IM.I59H1 BDF (pressure)": (
        "signal/tests/data/IM.I59H1..BDF_2020_10_31.mseed",
        "signal/tests/data/IM.I59H1..BDF_2020_10_31.xml",
    ),
    "NZ.CRLZ HHZ (SAC, RESP)": (
        "signal/tests/data/CRLZ.HHZ.10.NZ.SAC",
        "signal/tests/data/RESP.NZ.CRLZ.10.HHZ",
    ),
    "ObsPy's example (3 traces)": (None, None),
}


@pytest.fixture(scope="module")
def pairs():
    _require_data()
    out = {}
    for name, (wf, xml) in PAIRS.items():
        inv = read_inventory(obspy_data(xml)) if xml else read_inventory()
        st = (read(obspy_data(wf)) if wf else read()).split()
        st.traces = [tr for tr in st if _has_response(inv, tr)]
        assert len(st)
        out[name] = (st, inv)
    return out


def _has_response(inv, tr) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inv.get_response(tr.id, tr.stats.starttime)
    except Exception:
        return False
    return True


def configs(fs: float):
    """A deterministic spread of the parameter grid."""
    grid = itertools.product(
        ["VEL", "DISP", "ACC", "DEF"],
        [None, 0, 60, 200],
        [None, (0.001, 0.005, fs * 0.3, fs * 0.45)],
        [True, False],
        [True, False],
        [0.05, 0.3],
    )
    keys = ("output", "water_level", "pre_filt", "zero_mean", "taper", "taper_fraction")
    return [dict(zip(keys, c, strict=True)) for c in list(grid)[::7]]


def theirs(st, inv, method="remove_response", **kw) -> obspy.Stream:
    """ObsPy's result."""
    out = st.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(out, method)(inv, **kw)


def ours(st, inv, method="remove_response", **kw) -> seis.Spool:
    """seis's: a patch per trace."""
    spool = seis.Spool.from_obspy(st)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResponseWarning)
        return getattr(spool, method)(inv, **kw)


def assert_like_obspy(found, expected, rtol=1e-9):
    """The traces of ObsPy, within ``rtol`` of each one's largest absolute
    value, non-finite values in the same places."""
    assert len(found) == len(expected)
    for patch, tr in zip(found, expected, strict=True):
        (same,) = patch.to_obspy()
        assert same.id == tr.id and same.stats.starttime == tr.stats.starttime
        a, b = same.data, tr.data
        np.testing.assert_array_equal(np.isfinite(a), np.isfinite(b))
        if (ok := np.isfinite(b)).any():
            peak = np.abs(b[ok]).max()
            assert np.abs(a[ok] - b[ok]).max() <= rtol * peak, tr.id


def same_as_obspy(st, inv, method="remove_response", rtol=1e-9, **kw):
    assert_like_obspy(ours(st, inv, method, **kw), theirs(st, inv, method, **kw), rtol)


def test_bundled_data(pairs):
    compared = rejected = 0
    for name, (st, inv) in pairs.items():
        for cfg in configs(st[0].stats.sampling_rate):
            if "pressure" in name and cfg["output"] in ("DISP", "ACC"):
                # ObsPy converts pascals as if they were velocity.
                with pytest.raises(ValueError, match="cannot be converted"):
                    ours(st, inv, **cfg)
                rejected += 1
                continue
            same_as_obspy(st, inv, **cfg)
            compared += 1
        same_as_obspy(st, inv, "remove_sensitivity", rtol=1e-15)
    assert compared > 100 and rejected > 10


def test_a_patch_of_channels_as_each_alone():
    """Each channel of a patch, along either dimension, as ObsPy's trace."""
    rs = [seismometer(1500.0), seismometer(1600.0)]
    st = stream_of(rs)
    for tr in st:
        tr.data = tr.data[:3000]
    inv = inventory_of(st, rs)
    patch = seis.Patch.from_obspy(st)
    for method in METHODS:
        expected = np.stack([tr.data for tr in theirs(st, inv, method)])
        out = getattr(patch, method)(inv)
        turned = getattr(patch.transpose(), method)(inv)
        assert out.dims == patch.dims and turned.dims == patch.dims[::-1]
        peak = np.abs(expected).max()
        np.testing.assert_allclose(out.data, expected, rtol=0, atol=1e-9 * peak)
        np.testing.assert_array_equal(turned.data.T, out.data)


#: Channels of ObsPy's files whose samples only ObsPy changes, with the reason
#: seis gives, and those where only seis does: no stages, or a decimation that
#: lacks values evalresp insists on and does not use.
REFUSED = {
    ("XX.YY.00.ZZZ", "remove_sensitivity"): "an instrument sensitivity of 0.0",
    ("NZ.CHIT.41.LTZ", "remove_sensitivity"): "remove_response() takes its stages",
}
ONLY_SEIS = {
    ("TM.SKLT..BHZ", "remove_response"),
    ("QI.TPASS.00.BDF", "remove_response"),
    ("IU.ANMO.00.BH1", "remove_sensitivity"),
}


#: Channels whose first stage is a polynomial that ObsPy does not take as the
#: file has it, with the reason and the polynomial of their samples.
POLYNOMIALS = {
    "XH.DR01.30.LDO": ("the overall sensitivity, 4.9 % off its slope", (800, 1.5e-4)),
    "UO.BEER.EP.BDO": ("no slope", (80_000, 0.015)),
    "BK.CMB..LKS": (
        "the first coefficient alone",
        (
            *(12.5091, 13.8687, 4.31802, 1.44163, 0.829113),
            *(0.738976, 0.41094, 0.121068, 0.017856, 0.001043),
        ),
    ),
    **dict.fromkeys(
        [f"IU.ANMO.{loc}.VM{k}" for loc in ("00", "10") for k in "12Z"]
        + ["IU.ANMO.35.LDO", "IU.ANMO.50.LDO"],
        ("the stage's own gain, which StationXML 1.1 does not allow", (0, 0.1)),
    ),
}


def _every_file():
    """The files of ObsPy's tests that may have responses, but those with a
    random number in every element, which are no instruments."""
    paths = {Path(p.values[0]) for p in FILES} | set(map(Path, corpus_files()))
    for path in sorted(paths):
        if "full_random" not in path.name:
            yield pytest.param(path, id=path.name)


@pytest.mark.parametrize("path", _every_file())
def test_every_response_of_obspys_files(path):
    """Each channel of each file, as ObsPy removes its response."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            inv = read_inventory(str(path))
        except Exception:
            with pytest.raises(ValueError):
                seis.read_inventory(path)
            return
        mine = seis.read_inventory(path)
    rng = np.random.default_rng(7)
    for net, sta, cha in ((n, s, c) for n in inv for s in n for c in s):
        if cha.response is None or "." in (cha.location_code + cha.code):
            continue
        tr = obspy.Trace(rng.standard_normal(600).cumsum())
        tr.stats.update(
            {
                "network": net.code,
                "station": sta.code,
                "location": cha.location_code,
                "channel": cha.code,
                "sampling_rate": cha.sample_rate or 1.0,
                "starttime": (cha.start_date or UTCDateTime(2020, 1, 1)) + 3600,
            }
        )
        # (without a water level, what is far down the stop band of an
        # instrument is rounding noise, in evalresp and in seis: so too past
        # the Nyquist frequency of its last stage, which is below that of the
        # trace where the file states no sampling rate, as for US.AAM.00.VH1)
        last = [
            s.decimation_input_sample_rate / s.decimation_factor
            for s in cha.response.response_stages
            if s.decimation_input_sample_rate and s.decimation_factor
        ][-1:]
        rate = min([tr.stats.sampling_rate, *last])
        band = tuple(f * rate for f in (0.002, 0.005, 0.15, 0.2))
        raw = {"output": "DEF", "water_level": None, "pre_filt": band}
        for method, kw in (
            ("remove_response", {"output": "VEL"}),
            ("remove_response", raw),
            ("remove_sensitivity", {}),
        ):
            results = []
            for remove, of in ((theirs, inv), (ours, mine)):
                try:
                    results.append(remove(obspy.Stream([tr]), of, method, **kw))
                except Exception as e:
                    results.append(e)
            want, got = results
            if not isinstance(got, Exception) and not isinstance(want, Exception):
                if method == "remove_sensitivity":
                    units = cha.response.instrument_sensitivity.input_units
                    want[0].data = want[0].data * {"nm/s": 1e-9}.get(units, 1.0)
                elif tr.id in POLYNOMIALS:
                    found, c = want[0].data, POLYNOMIALS[tr.id][1]
                    want[0].data = np.polynomial.Polynomial(c)(tr.data)
                    assert not np.allclose(found - c[0], want[0].data - c[0])
                assert_like_obspy(got, want)
            elif isinstance(want, Exception):
                assert isinstance(got, ValueError) or (tr.id, method) in ONLY_SEIS
            else:
                assert REFUSED[tr.id, method] in str(got)
            if isinstance(got, Exception):
                assert tr.id in str(got)


# --------------------------------------------------------------------------
# synthetic data and inventories
# --------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, 1500.0])
@pytest.mark.parametrize(
    "dtype", ["float64", "float32", "int32", "int64", "int16", "uint8", "uint16"]
)
def test_dtypes(dtype, value):
    """float64 from remove_response; float32 stays in remove_sensitivity."""
    rs = [seismometer(1500.0), seismometer(1600.0)]
    if value is not None:
        rs[0].instrument_sensitivity.value = value
    st = stream_of(rs, dtype="float64")
    for tr in st:
        small = dtype in ("int16", "uint8", "uint16")
        tr.data = (tr.data % 100 if small else tr.data).astype(dtype)
    inv = inventory_of(st, rs)
    same_as_obspy(st, inv)
    assert {p.dtype for p in ours(st, inv)} == {np.dtype("f8")}
    single = dtype == "float32"
    same_as_obspy(st, inv, "remove_sensitivity", rtol=1e-7 if single else 1e-15)
    kept = {p.dtype for p in ours(st, inv, "remove_sensitivity")}
    assert kept == {np.dtype("f4" if single else "f8")}


def test_lists_of_inventories():
    """Inventories and networks in any order; nothing else."""
    rs = [seismometer(1500.0), seismometer(1600.0), seismometer(1700.0)]
    st = stream_of(rs)
    split = [inventory_of(st[:1], rs[:1]), inventory_of(st[1:], rs[1:])[0]]
    for inv in (split, split[::-1], tuple(split)):
        assert_like_obspy(ours(st, inv), theirs(st, inventory_of(st, rs)))
    patch = seis.Patch.from_obspy(st[0])
    for method in METHODS:
        for wrong in (None, 3, [*split, 3], [None], ["inv.xml"]):
            with pytest.raises(TypeError, match="inventory"):
                getattr(patch, method)(wrong)
        table = seis.Inventory.from_obspy(split[0]).channels
        with pytest.raises(TypeError, match="a DataFrame has no responses"):
            getattr(patch, method)(table)


def test_an_inventory_file_is_read_first(tmp_path):
    """A file name is not an inventory: ``TypeError`` points to
    ``seis.read_inventory``, with which the result matches ObsPy's."""
    rs = [seismometer(1500.0)]
    st = stream_of(rs)
    path = tmp_path / "inv.xml"
    inventory_of(st, rs).write(str(path), format="STATIONXML")
    patch = seis.Patch.from_obspy(st)
    for inventory in (str(path), path, bytes(path)):
        for method in METHODS:
            with pytest.raises(TypeError, match=r"seis\.read_inventory\(path\)"):
                getattr(patch, method)(inventory)
    expected = theirs(st, read_inventory(str(path)))
    assert_like_obspy(ours(st, seis.read_inventory(path)), expected)


def test_an_epoch_that_ends_counts_where_no_other_contains_it():
    """The next one may be in another inventory, before or after it."""
    old, new = seismometer(1500.0), seismometer(3000.0)
    st = stream_of([old])
    before, after = inventory_of(st, [old], end=T0), inventory_of(st, [new], start=T0)
    for inv in ([before, after], [after, before]):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            spool = seis.Spool.from_obspy(st).remove_response(
                inv, hide_sensitivity_mismatch_warning=True
            )
        assert_like_obspy(spool, theirs(st, after))
    assert_like_obspy(ours(st, before), theirs(st, before))


def test_a_station_that_is_open_counts_before_one_that_is_not():
    """In one inventory or in two, in any order: the channels themselves are
    open in both stations."""
    st = stream_of([seismometer(1500.0)])
    old = inventory_of(st, [seismometer(1500.0)])
    new = inventory_of(st, [seismometer(3000.0)])
    old[0][0].end_date, new[0][0].start_date = T0 - 100, T0 - 50
    both = old.copy() + new.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for inv in (both, [old, new], [new, old]):
            spool = seis.Spool.from_obspy(st).remove_response(
                inv, hide_sensitivity_mismatch_warning=True
            )
            assert_like_obspy(spool, theirs(st, new))
    assert_like_obspy(ours(st, old), theirs(st, old))


def test_of_obspys_inventories_only_the_codes_of_the_records_are_converted(monkeypatch):
    """Also of networks and lists, with every epoch of the codes."""
    rs = [seismometer(1500.0 + k) for k in range(4)]
    st = stream_of(rs)
    inv = inventory_of(st, rs, extra=[("S1", rs[0], None, T0 - 100)])
    inv[0][1].channels.append(inv[0][0][0])
    inv[0][1].channels[-1].code = "HHN"
    inv += inventory_of(st, rs)
    inv[1].code = "YY"
    converted, convert = [], seis.Inventory.from_obspy

    def spy(part):
        converted.append(convert(part))
        return converted[-1]

    monkeypatch.setattr(seis.Inventory, "from_obspy", spy)
    before = pickle.dumps(inv)
    for given in (inv, inv[0], [inv]):
        assert_like_obspy(ours(st[1:2], given), theirs(st[1:2], inv))
        channels = converted.pop().channels
        assert len(channels) == 2
        assert set(channels["station"] + channels["channel"]) == {"S1HHZ"}
        assert not converted
    assert pickle.dumps(inv) == before


def test_missing_responses():
    rs = [seismometer(1500.0), seismometer(1600.0)]
    st = stream_of(rs)
    spool = seis.Spool.from_obspy(st)
    for method in METHODS:
        with pytest.raises(
            ValueError, match=r"no response in the inventory for XX\.S1"
        ):
            getattr(spool, method)(inventory_of(st[:1], rs[:1]))
        # Outside the epoch either, and no code matches a longer one.
        late = inventory_of(st, rs, start=T0 + 10)
        with pytest.raises(ValueError, match="no response in the inventory"):
            getattr(spool, method)(late)
        st[1].stats.location = "A.B"
        with pytest.raises(ValueError, match="no response in the inventory"):
            getattr(seis.Patch.from_obspy(st[1]), method)(inventory_of(st, rs))
        st[1].stats.location = ""


def test_missing_responses_are_all_named():
    """One error names every channel without a response, each once (Green
    River case study: fixing them one error at a time), with the way out."""
    rs = [seismometer(1500.0), seismometer(1600.0), seismometer(1700.0)]
    st = stream_of(rs)
    with pytest.raises(ValueError) as err:
        ours(st + st[1:2].copy(), inventory_of(st[:1], rs[:1]))
    message = str(err.value)
    assert message.startswith(
        f"no response in the inventory for 2 channels ({st[1].id} at "
    )
    assert message.count(st[1].id) == 1 and st[2].id in message
    assert "leave out such channels with select()" in message


def test_several_matches_use_the_first():
    rs = [seismometer(1500.0)]
    st = stream_of(rs)
    second = seismometer(3000.0)
    inv = inventory_of(st, rs, extra=[("S0", second, None, None)])
    several = r"more than one matching response; using the first: XX\.S0\.\.HHZ"
    for given in (seis.Spool.from_obspy(st), seis.Patch.from_obspy(st)):
        for method in METHODS:
            with pytest.warns(ResponseWarning, match=several) as w:
                getattr(given, method)(inv)
            assert w[0].filename == __file__
    assert_like_obspy(ours(st, inv), theirs(st, inv))
    # Channels outside the trace's time do not count.
    inv = inventory_of(st, rs, extra=[("S0", second, T0 + 100, None)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        given.remove_response(inv, hide_sensitivity_mismatch_warning=True)


class TestChangesDuringTheRecord:
    """The response at the start of a record is used to its end."""

    CHANGE = "begins before the record ends"

    def given(self, *later):
        """Two channels, and an inventory with other epochs of the first
        after 2 s and so on."""
        rs = [seismometer(1500.0), seismometer(1600.0)]
        st = stream_of(rs)
        times = [T0 + 2 * (k + 1) for k in range(len(later))]
        extra = [("S0", r, t, None) for r, t in zip(later, times, strict=True)]
        return st, inventory_of(st, rs, extra=extra)

    @pytest.mark.parametrize("method", METHODS)
    def test_another_response(self, method):
        st, inv = self.given(seismometer(3000.0), seismometer(4000.0))
        spool = seis.Spool.from_obspy(st)
        another = inventory_of(st[1:], [seismometer(3000.0)], start=T0 + 3)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(spool, method)([inv, another])
        (one,) = (w for w in caught if self.CHANGE in str(w.message))
        named = (f"XX.S{k}..HHZ at {str(T0 + 2 + k)[:19]}" for k in range(2))
        assert str(one.message).endswith(f"time=...)): {', '.join(named)}.")
        assert one.filename == __file__ and one.category is ResponseWarning
        # Before the change there is nothing to say.
        early = spool.select(time=(None, str(T0 + 2)))
        with warnings.catch_warnings():
            warnings.filterwarnings("error", self.CHANGE)
            getattr(early, method)(inv)

    @pytest.mark.parametrize("above", ["station", "network"])
    @pytest.mark.parametrize("method", METHODS)
    def test_another_epoch_of_the_station(self, method, above):
        """Its channels may state no epoch of their own."""
        st = stream_of([seismometer(1500.0)])
        old, new = (inventory_of(st, [seismometer(s)]) for s in (1500.0, 6000.0))
        first, second = (x[0] if above == "network" else x[0][0] for x in (old, new))
        first.end_date = second.start_date = T0 + 2
        # (one that ended long ago in the later epoch begins no more)
        gone = inventory_of(st, [seismometer(9.0)], start=T0 - 99, end=T0 - 50)
        new[0][0].channels += gone[0][0].channels
        both = old + new
        spool = seis.Spool.from_obspy(st)
        with pytest.warns(ResponseWarning, match=self.CHANGE) as caught:
            getattr(spool, method)(both)
        (one,) = (w for w in caught if self.CHANGE in str(w.message))
        assert str(one.message).endswith(f"XX.S0..HHZ at {str(T0 + 2)[:19]}.")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", self.CHANGE)
            getattr(spool.select(time=(None, str(T0 + 2))), method)(both)
            getattr(spool.select(time=(str(T0 + 2), None)), method)(both)

    @pytest.mark.parametrize("of", ["channel", "station", "network"])
    @pytest.mark.parametrize("method", METHODS)
    def test_at_the_change_of_two_inventories(self, method, of):
        """The epoch that begins there counts, whatever their order."""
        st = stream_of([seismometer(1500.0)])
        epochs = [inventory_of(st, [seismometer(s)]) for s in (1500.0, 6000.0)]
        for inv, end in zip(epochs, ("end_date", "start_date"), strict=True):
            network = inv[0]
            one = {"network": network, "station": network[0], "channel": network[0][0]}
            setattr(one[of], end, T0 + 2)
        late = seis.Spool.from_obspy(st).select(time=(str(T0 + 2), None))
        want = getattr(late, method)(epochs[1])[0].data
        for given in (epochs, epochs[::-1]):
            with warnings.catch_warnings():
                warnings.filterwarnings("error", "Found more than one")
                out = getattr(late, method)(given)
            np.testing.assert_array_equal(out[0].data, want)
        assert not np.array_equal(getattr(late, method)(epochs[0])[0].data, want)

    @pytest.mark.parametrize("of", [0, 1])
    @pytest.mark.parametrize("method", METHODS)
    def test_at_the_end_of_a_station(self, method, of):
        """Or of a network: it still counts, beside one that ended before."""
        st = stream_of([seismometer(1500.0)])
        gone, ends = (inventory_of(st, [seismometer(s)]) for s in (6000.0, 1500.0))
        for inv, end in ((gone, T0 - 86400), (ends, T0)):
            (inv[0], inv[0][0])[of].end_date = end
        spool = seis.Spool.from_obspy(st)
        want = getattr(spool, method)(ends)[0].data
        for given in ([gone, ends], [ends, gone]):
            out = getattr(spool, method)(given)[0].data
            np.testing.assert_array_equal(out, want)
        assert not np.array_equal(getattr(spool, method)(gone)[0].data, want)

    @pytest.mark.parametrize("method", METHODS)
    def test_an_epoch_with_the_same_response(self, method):
        """Many begin for another reason, as a new datalogger's clock."""
        st, inv = self.given(seismometer(1500.0))
        with warnings.catch_warnings():
            warnings.filterwarnings("error", self.CHANGE)
            getattr(seis.Spool.from_obspy(st), method)(inv)

    def test_a_response_of_the_same_sensitivity(self):
        """It matters to the response only."""
        other = seismometer(1500.0)
        sensor = other.response_stages[0]
        sensor.poles = [2 * p for p in sensor.poles]
        st, inv = self.given(other)
        spool = seis.Spool.from_obspy(st)
        with pytest.warns(ResponseWarning, match=self.CHANGE):
            spool.remove_response(inv)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", self.CHANGE)
            spool.remove_sensitivity(inv)


def polynomial_stream():
    tr = obspy.Trace(
        np.linspace(100.0, 2000.0, 500),
        {"network": "NZ", "station": "CHIT", "location": "41", "channel": "LTZ"},
    )
    tr.stats.starttime = UTCDateTime(2022, 1, 1)
    return obspy.Stream([tr])


def test_inventories_are_not_modified():
    rs = [
        seismometer(1500.0),
        response([polynomial(1), digitizer(2)], 3.0),
        _instrument_polynomial(polynomial(1)),
    ]
    st = stream_of(rs)
    inventories = [inventory_of(st, rs)]
    if corpus_files():
        # ObsPy stores a recalculated sensitivity in this one.
        inventories.append(
            read_inventory(obspy_data("core/tests/data/polynomial_response.xml"))
        )
    for inv, traces in zip(inventories, [st, polynomial_stream()], strict=False):
        before = pickle.dumps(inv)
        ours(traces, inv)
        assert pickle.dumps(inv) == before
        theirs(traces, inv)
        if inv is not inventories[0]:
            assert pickle.dumps(inv) != before  # (ObsPy does modify it)


def test_errors_name_the_channel_and_skip_unselected_stages():
    """A stage ObsPy cannot use fails only when it is selected."""
    broken = fir(3)
    broken.decimation_factor = None
    rs = [response([pz(1, decimation_correction=0.0), digitizer(2), broken], 7.0)]
    st = stream_of(rs)
    inv = inventory_of(st, rs)
    with pytest.raises(ValueError):
        theirs(st, inv)
    with pytest.raises(ValueError, match=r"XX\.S0\.\.HHZ: "):
        ours(st, inv)
    same_as_obspy(st, inv, end_stage=2)


def test_one_sample():
    """ObsPy's taper fails on one sample (numpy broadcasting); seis
    tapers it to 0."""
    rs = [seismometer(1500.0)]
    st = stream_of(rs, n=1)
    inv = inventory_of(st, rs)
    with pytest.raises(ValueError):
        theirs(st, inv)
    assert ours(st, inv)[0].data.tolist() == [[0.0]]
    same_as_obspy(st, inv, taper=False)


# --------------------------------------------------------------------------
# polynomial responses
# --------------------------------------------------------------------------


def _instrument_polynomial(stage):
    """A response that is a polynomial and has no stages."""
    r = response([stage], None)
    r.response_stages, r.instrument_polynomial = [], stage
    return r


def test_a_polynomial_of_a_file():
    """A line whose sensitivity ObsPy makes of the stages."""
    _require_data()
    inv = read_inventory(obspy_data("core/tests/data/polynomial_response.xml"))
    for output in ("VEL", "DEF"):
        same_as_obspy(polynomial_stream(), inv, output=output, rtol=1e-14)


def test_a_polynomial_that_gives_counts_has_the_digitizer_in_it():
    """As in ObsPy's RESP.blockette_62: the gain of a later stage from volts is
    in the polynomial already, that of one from counts is not."""

    def removed(of, to, reported=None):
        sensor, recorder = polynomial(1, (800.0, 0.5)), digitizer(2, 1000.0)
        sensor.output_units, recorder.input_units = to, of
        rs = [response([sensor, recorder, gain(3, 4.0)], reported)]
        st = stream_of(rs)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            (patch,) = seis.Spool.from_obspy(st).remove_response(inventory_of(st, rs))
        said = ["more than 5 percent: XX.S0..HHZ" in str(one.message) for one in w]
        return (patch.data[0] - 800.0) / st[0].data / 0.5, said

    for of, to, gains in (
        ("V", "COUNTS", 4.0),
        ("V", "count", 4.0),
        ("COUNTS", "COUNTS", 4000.0),
        ("V", "V", 4000.0),
        ("VOLTS", "V", 4000.0),
    ):
        slope, said = removed(of, to)
        np.testing.assert_allclose(slope, 1.0 / gains, rtol=1e-9)
        assert not said
        # (the sensitivity is the gain over the slope)
        assert not removed(of, to, 2.0 * gains * 1.04)[1]
        assert removed(of, to, 2.0 * gains * 1.06)[1] == [True]


def test_polynomials():
    """Of the samples divided by the gains of the later stages."""
    digitizer_gain = 1000.0

    def removed(coefficients):
        rs = [
            response([polynomial(1, coefficients), digitizer(2, digitizer_gain)], 500),
            response([polynomial(1, coefficients, 0.5)], None),
            _instrument_polynomial(polynomial(1, coefficients)),
            seismometer(1500.0),
        ]
        st = stream_of(rs)
        inv = inventory_of(st, rs)
        return st, ours(st, inv), theirs(st, inv)

    # ObsPy divides by the sensitivity, here that of the stages: the same for
    # a line.
    _, line, expected = removed((0.5, 2.0))
    assert_like_obspy(line, expected, rtol=1e-12)
    coefficients = (0.5, 2.0, -3e-3, 1e-5)
    st, curve, expected = removed(coefficients)
    for tr, patch, g in zip(st, curve, (digitizer_gain, 1.0, 1.0), strict=False):
        want = np.polynomial.Polynomial(coefficients)(tr.data / g)
        np.testing.assert_allclose(patch.data[0], want, rtol=1e-12)
    assert_like_obspy(curve[2:], expected[2:], rtol=1e-12)


def test_gains_after_a_polynomial_need_no_frequency():
    rs = [response([polynomial(1, (0.0, 2.0)), digitizer(2, 100.0)], None)]
    rs[0].response_stages[1].stage_gain_frequency = None
    st = stream_of(rs)
    (patch,) = ours(st, inventory_of(st, rs))
    np.testing.assert_allclose(patch.data[0], st[0].data * 0.02, rtol=1e-15)


def test_an_instrument_polynomial_is_of_all_stages():
    """Its units are those of the response; it does not stand for stages that
    are there and not selected."""
    r = _instrument_polynomial(polynomial())
    one = seis_response(r)
    assert (one.input_units, one.output_units) == ("M/S", "V")
    r.response_stages = [polynomial(1), digitizer(2)]
    st = stream_of([r])
    with pytest.raises(ValueError, match="no stages to evaluate"):
        ours(st, inventory_of(st, [r]), start_stage=3)


@pytest.mark.parametrize("sensitivity", [None, 2.0])
def test_units_of_a_gain_alone(sensitivity):
    """ObsPy's writer leaves out the units of a stage without a filter."""
    rs = [response([gain(1, 2.0, units=("NM/S", "COUNTS"))], sensitivity)]
    st = stream_of(rs)
    same_as_obspy(st, inventory_of(st, rs))


def test_sensitivities_that_are_none():
    st = stream_of([seismometer(1500.0)])
    plain = inventory_of(st, [response([pz(1), digitizer(2)], None)])
    with pytest.raises(ValueError, match=r"HHZ: .* no instrument sens.*; remove_resp"):
        ours(st, plain, "remove_sensitivity")
    for value in (0.0, np.nan, np.inf):
        of = inventory_of(st, [seismometer(1500.0)])
        of[0][0][0].response.instrument_sensitivity.value = value
        with pytest.raises(ValueError, match=f"HHZ: an instrument sens.* of {value}"):
            ours(st, of, "remove_sensitivity")


# --------------------------------------------------------------------------
# parameters and warnings
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw, error, match",
    [
        ({"output": "SPEED"}, ValueError, "output"),
        ({"output": 3}, ValueError, "output"),
        ({"water_level": np.inf}, ValueError, "water_level"),
        ({"water_level": "60"}, TypeError, "water_level"),
        ({"water_level": True}, TypeError, "water_level"),
        ({"pre_filt": (1, 2)}, ValueError, "pre_filt"),
        ({"pre_filt": (3, 2, 1, 0)}, ValueError, "pre_filt"),
        ({"pre_filt": (1, 2, 3, np.nan)}, ValueError, "pre_filt"),
        ({"pre_filt": ("a", "b", "c", "d")}, TypeError, "pre_filt"),
        ({"taper_fraction": 1.5}, ValueError, "taper_fraction"),
        ({"taper_fraction": "x"}, TypeError, "taper_fraction"),
        ({"bogus": 1}, TypeError, "bogus"),
        ({"start_stage": "1"}, TypeError, "start_stage"),
        ({"start_stage": True}, TypeError, "start_stage"),
        ({"start_stage": 1.5}, TypeError, "start_stage"),
        ({"start_stage": 7}, ValueError, "no stages"),
    ],
)
def test_bad_parameters(kw, error, match):
    rs = [seismometer(1500.0)]
    st = stream_of(rs)
    with pytest.raises(error, match=match):
        ours(st, inventory_of(st, rs), **kw)


def test_parameter_forms():
    rs = [seismometer(1500.0)]
    st = stream_of(rs)
    inv = inventory_of(st, rs)
    for kw in (
        {"output": "disp", "pre_filt": [0.01, 0.02, 30, 40]},
        {"water_level": 10, "taper": False, "taper_fraction": 7},
        {"start_stage": 1, "end_stage": 2.0, "hide_sensitivity_mismatch_warning": True},
        {"zero_mean": False, "taper_fraction": 1},
    ):
        same_as_obspy(st, inv, **kw)


def test_warnings_are_aggregated():
    mismatched = response([pz(1), gain(2)], 1.0)
    listed = response([response_list(1), gain(2)], None)
    rs = [mismatched, mismatched, listed, response([polynomial(1)], None)]
    st = stream_of(rs, sr=200.0)
    inv = inventory_of(st, rs)
    spool = seis.Spool.from_obspy(st)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        spool.remove_response(inv, pre_filt=(0.5, 1, 30, 35))
    found = [x for x in w if x.category is ResponseWarning]
    # Attributed to the code that called remove_response.
    assert {x.filename for x in found} == {__file__}
    texts = sorted(str(x.message) for x in found)
    assert len(texts) == 2, texts
    assert "extrapolated" in texts[0] and texts[0].endswith("XX.S2..HHZ.")
    assert "differ by more than 5 percent: XX.S0..HHZ, XX.S1..HHZ." in texts[1]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        spool.remove_response(inv, hide_sensitivity_mismatch_warning=True)
    assert not any("percent" in str(x.message) for x in w)
    many = stream_of([mismatched] * 13)
    with pytest.warns(
        ResponseWarning, match=r"XX\.S8\.\.HHZ, XX\.S9\.\.HHZ and 3 more\.$"
    ):
        seis.Spool.from_obspy(many).remove_response(
            inventory_of(many, [mismatched] * 13)
        )
    poly = polynomial(2, (0.5, 2.0))
    poly.input_units = "V"
    offset = response([pz(1), poly], None)
    with pytest.warns(ResponseWarning, match="DC offset"):
        spool[0].remove_response(inventory_of(st[:1], [offset]), output="DEF")


# --------------------------------------------------------------------------
# the units of remove_sensitivity
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("units", "si", "data_units", "data_type"),
    [
        ("M/S", 1.0, "m/s", "velocity"),
        ("NM/S", 1e-9, "m/s", "velocity"),
        ("nm s^-1", 1e-9, "m/s", "velocity"),
        ("M/S**2", 1.0, "m/s^2", "acceleration"),
        ("CM/SEC**2", 1e-2, "m/s^2", "acceleration"),
        ("M", 1.0, "m", "displacement"),
        ("PA", 1.0, "", ""),
        ("M/M", 1.0, "", ""),
        ("C", 1.0, "", ""),  # (degrees, not the speed of light)
        ("AU", 1.0, "", ""),
        ("", 1.0, "", ""),
    ],
)
@pytest.mark.parametrize("read", [read_inventory, seis.read_inventory])
def test_sensitivity_in_si(units, si, data_units, data_type, read, tmp_path):
    """Ground motion in SI units, whatever units the sensitivity is for; its
    other units are not stated."""
    rs = [seismometer(1500.0)]
    rs[0].instrument_sensitivity.input_units = units
    st = stream_of(rs)
    inventory_of(st, rs).write(str(tmp_path / "i.xml"), format="STATIONXML")
    patch = seis.Patch.from_obspy(st)
    out = patch.remove_sensitivity(read(str(tmp_path / "i.xml")))
    (expected,) = theirs(st, inventory_of(st, rs), "remove_sensitivity")
    np.testing.assert_allclose(out.data[0], expected.data * si, rtol=1e-15)
    assert out == out.update_attrs(data_units=data_units, data_type=data_type)
    assert out.attrs["history"][-1] == "remove_sensitivity()"


def test_sensors_of_several_kinds():
    """The channels of one patch are each in their own unit, which the patch
    does not state."""
    rs = [seismometer(1500.0) for _ in range(3)]
    for r, units in zip(rs, ("M/S", "NM/S", "C"), strict=True):
        r.instrument_sensitivity.input_units = units
    st = obspy.Stream([tr.slice(T0, T0 + 10) for tr in stream_of(rs)])
    inv = inventory_of(st, rs)
    out = seis.Patch.from_obspy(st).remove_sensitivity(inv)
    expected = theirs(st, inv, "remove_sensitivity")
    for row, tr, si in zip(out.data, expected, (1.0, 1e-9, 1.0), strict=True):
        np.testing.assert_allclose(row, tr.data * si, rtol=1e-15)
    assert out == out.update_attrs(data_units="", data_type="")


@pytest.mark.parametrize(
    ("units", "si"),
    [
        ("NM/S", 1e-9),
        ("nm s^-1", 1e-9),
        ("um/s", 1e-6),
        ("CM/SEC**2", 1e-2),
        ("NM/(S**2)", 1e-9),
    ],
)
def test_units_in_any_spelling(units, si):
    """Both removals take the unit of length for what it is, also where ObsPy
    does not."""
    accelerometer = "2" in units
    made = []
    for name in ("M/S**2" if accelerometer else "M/S", units):
        r = seismometer(1500.0)
        r.response_stages[0].input_units = name
        r.instrument_sensitivity.input_units = name
        st = stream_of([r])
        patch, inv = seis.Patch.from_obspy(st), inventory_of(st, [r])
        outputs = ("DISP", "VEL", "ACC", "DEF")
        made.append([patch.remove_response(inv, output) for output in outputs])
        made[-1].append(patch.remove_sensitivity(inv))
    for want, got in zip(*made, strict=True):
        np.testing.assert_allclose(got.data, want.data * si, rtol=1e-9)
        for name in ("data_units", "data_type"):
            assert got.attrs[name] == want.attrs[name]


def test_a_missing_response_is_found_before_samples_are_read(tmp_path, monkeypatch):
    def rows(patch):
        raise AssertionError("samples were read")

    st = stream_of([seismometer(1500.0)])
    st.write(str(tmp_path / "a.mseed"), format="MSEED")
    monkeypatch.setattr("seis._patch._convert.rows", rows)
    spool = seis.spool(tmp_path / "a.mseed")
    for method in METHODS:
        with pytest.raises(ValueError, match="no response in the inventory"):
            getattr(spool, method)(obspy.Inventory())


def test_sensitivities_of_two_kinds_have_no_units():
    rs = [seismometer(1500.0), seismometer(1500.0)]
    st = stream_of(rs)
    for tr in st:
        tr.data = tr.data[:3000]
    rs[1].instrument_sensitivity.input_units = "M/S**2"
    inv = inventory_of(st, rs)
    both = seis.Patch.from_obspy(st).remove_sensitivity(inv)
    assert both == both.update_attrs(data_units="", data_type="")
    each = [p.attrs["data_type"] for p in ours(st, inv, "remove_sensitivity")]
    assert each == ["velocity", "acceleration"]
