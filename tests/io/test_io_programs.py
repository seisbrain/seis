"""
Every program's own files are read and written in one form (AGENTS.md, I/O).

Readers are ``read_<file>(path=None, *, text=None)``: ``path`` is a path,
bytes or a file object, ``text=`` the file's text, exactly one of them, and
any other argument keyword-only. Writers are ``write_<file>(<data>...,
path)``: ``path`` is a path or a binary file object, and they return None.
Each program package exposes its ``io`` module, not its readers.
"""

from __future__ import annotations

import importlib
import inspect
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import seis.io as sio
from seis.core.tables import EventTables
from seis.locate.growclust import io as gio
from seis.locate.hypodd import io as dio
from seis.locate.hypoinverse import CrustModel
from seis.locate.hypoinverse import io as hio
from seis.locate.nonlinloc import io as nio
from seis.source.hash import io as hash_io
from seis.source.isola import io as isola_io

VENDOR = Path(__file__).parents[2] / "vendor"
NLL_DATA = Path(__file__).parents[1] / "nonlinloc" / "data"

PROGRAMS = {
    "seis.locate.hypoinverse": hio,
    "seis.locate.nonlinloc": nio,
    "seis.locate.growclust": gio,
    "seis.locate.hypodd": dio,
    "seis.source.hash": hash_io,
    "seis.source.isola": isola_io,
}

# Readers of several files, or of a binary file, take no ``text=``.
NOT_ONE_TEXT_FILE = {
    hio.read_inputs,
    dio.read_inputs,
    nio.read_scatter,
    isola_io.read_elemse,
    isola_io.read_elemse_inputs,
}
# Writers of relocation results, tested on a relocation's results in
# tests/hypodd/test_hypodd_io.py::test_relocation_outputs_round_trip.
HYPODD_RESULTS = {dio.write_reloc, dio.write_loc, dio.write_res, dio.write_sta}


def vendor(*parts: str) -> str:
    return VENDOR.joinpath(*parts).read_text()


def crt_text() -> str:
    """A small CRT travel-time table."""
    model = CrustModel.table(
        "T",
        0.000125,
        np.array([0.0, 60000.0]),
        np.array([4000.0, 7000.0]),
        (2000.0, 2, 4000.0, 2, 1000.0, 2, 2000.0, 2),
        np.array([0, 10, 20, 30, 40]),
        np.arange(25).reshape(5, 5) * 100 - 32000,
    )
    out = io.BytesIO()
    hio.write_crt(model, out)
    return out.getvalue().decode()


GRID_HEADER = (
    "1 277 83  0.000000 0.000000 -1.000000  0.500000 0.500000 0.500000 TIME2D FLOAT\n"
    "XX_S003_-- 34.501056 -0.212019 0.000000\n"
    "TRANSFORM  AZIMUTHAL_EQUIDIST RefEllipsoid WGS-84  LatOrig 40.002608  "
    "LongOrig -119.991819  RotCW 0.000000\n"
)
EVLIST = (
    "2012 10 13 5 53 3.920 39.66333 -119.68800 7.500 0.01 0.000 0.000 0.000 956586\n"
    "2013 1 2 23 0 59.125 -12.50000 170.25000 0.000 -0.50 0.000 0.000 0.000 17\n"
)
STLIST = "PAH    39.7106 -119.3854 1250.0\nCI SRV2   39.6533 -120.3432 -12.5\n"
XCORDATA = "#   956586   17  0.000\n    PAH -0.05600 0.9300 P\n    SRV2 0.25 -0.5 S\n"
CATALOG = (
    "2015  3 29  4 43 12.984   1252635  39.65270 -119.68200   8.012  0.21    1608"
    "       6       2     1     4     6  0.01  0.00  -1.000  -1.000  -1.000"
    "    39.65383 -119.68083   6.720\n"
)
CLUSTERS = (
    "       7       1  39.67480 -119.69170   9.730   0.000\n"
    "       7      891   1107342  0.25 2013 10 28 10  4 12.836  39.67480 -119.69170"
    "   9.730    0.0000    0.0000    0.0000  -1.000  -1.000  -1.000    39.67480"
    " -119.69170   9.730\n"
)
STATION_DAT = "ABC 35.50000 -122.33333 320\nDEF 35.60000 -122.20000 0\n"
EVENT_DAT = (
    "19970613  13443733   49.2424  -123.6192    3.42   1.5   0.03   0.05   0.10"
    "        1\n"
    "19970613  13450000   49.2500  -123.6000    3.50   0.0   0.00   0.00   0.00"
    "        2\n"
)
PHASE_DAT = (
    "# 1997 6 13 13 44 37.33 49.2424 -123.6192 3.42 1.5 0.03 0.05 0.10 1\n"
    "ABC 4.871 1 P\nDEF 7.043 0.5 S\n"
    "# 1997 6 13 13 45 0.00 49.25 -123.60 3.50 0 0 0 0 2\n"
    "ABC 4.9 -0.2 P\n"
)
DT_CT = "#  1  2\nABC 4.871 4.900 1.0 P\nDEF 7.043 7.100 0.5 S\n"
DT_CC = "# 1 2 0.0\nABC -0.029 0.9 P\nDEF -0.057 0.8 S\n"
PH2DT_INP = (
    "* ph2dt.inp\nstation.dat\nphase.dat\n"
    "     0      500     10     10     8      8      50\n"
)
HYPODD_INP = (
    "hypoDD_2\n-\ndt.ct\nevent.dat\nstation.dat\nhypoDD.loc\nhypoDD.reloc\n"
    "-\n-\n-\n2 3 150\n0 8 -9 -9 -9\n2 1 1 1\n"
    "4 -9 -9 -9 -9 1 0.5 -9 -9 70\n1\n0 4 15 30 -9\n5 6 6.6 8 -9\n"
    "1.75 1.75 1.75 1.75 -9\n0\n"
)
RELOC = (
    "        1  40.004057 -120.001921     8.708     1804.5     2031.7    -2543.9"
    "      2.5      2.6      6.6 2024  5  1 12  0 18.807  0.00     0     0   125"
    "   109 -9.000  0.005   1\n"
)
RES = "S013      -0.7528607         1         2 4    1.0000     0.340640    0.499993   1592.9\n"  # noqa: E501
STA = "S000      40.2282 -120.0000    0.0000    0.0000       0       0      48      36    0.0000    0.0046   1\n"  # noqa: E501


ALLSTAT = "AAA 1 1 1 2 0.0200 0.0300 0.0800 0.1000\nBBB 0 0 0.5 1 0.03 0.04 0.09 0.11\n"
INPINV = "".join(
    f"{line}\n"
    for line in (
        "  mode",
        "2",
        "  time step",
        "0.3",
        "  trial sources",
        "5",
        "  shifts",
        "  example",
        "-7 1 7",
        "  subevents",
        "1",
        "  filter",
        "  tapered",
        "0.03 0.04 0.05 0.06",
        "  data variance",
        "1.5e-11",
    )
)
RAW = "0.0 1e-6 -2e-6 3e-6\n0.25 4e-6 5e-6 -6e-6\n"
CRUSTAL = (
    "model\nnumber of layers\n    2\nParameters of the layers\nheader\n"
    "    0.000                5.000        2.900         2.500          300.0  150.0\n"
    "    3.000                6.200        3.600         2.800          600.0  300.0\n"
)
INV1 = (
    " isour,ishift,corr,moment,DC%,str,dip,rak,str,dip,rak\n"
    "     1     -3    0.414265       0.2169E+17     1.738"
    "    294     85    -27     26     62   -175\n"
)
INV3 = "     2     0  -1.0e+15  9.3e+15  -1.3e+15  8.8e+15  -4.8e+15  1.6e+15\n"
CORR = (
    " 2D correlation for isub=           1\n"
    "     1   -2.1000    0.3960       303.   82.  -42.        40.   48. -169."
    "    1.05   98.40  0.32665E-06  0.19119E+17\n"
)


def _stations():
    return dio.read_stations(text=STATION_DAT)


def _events_and_stations():
    return {"events": dio.read_events(text=EVENT_DAT), "stations": _stations()}


#: (reader, the text of a file it reads, its other keywords)
READERS = [
    (hio.read_stations, lambda: vendor("hypoinverse", "testone", "allseed.sta"), dict),
    (hio.read_delays, lambda: vendor("hypoinverse", "testone", "gey4.del"), dict),
    (hio.read_crh, lambda: vendor("hypoinverse", "testone", "gey.crh"), dict),
    (hio.read_crt, crt_text, dict),
    (hio.read_archive, lambda: vendor("hypoinverse", "testone", "testone.arc"), dict),
    (nio.read_control, lambda: (NLL_DATA / "control.in").read_text(), dict),
    (nio.read_control_inputs, lambda: (NLL_DATA / "control.in").read_text(), dict),
    (nio.read_obs, lambda: (NLL_DATA / "picks.obs").read_text(), dict),
    (nio.read_obs_inputs, lambda: (NLL_DATA / "picks.obs").read_text(), dict),
    (nio.read_hyp, lambda: (NLL_DATA / "event.hyp").read_text(), dict),
    (nio.read_grid_header, lambda: GRID_HEADER, dict),
    (gio.read_evlist_inputs, lambda: EVLIST, lambda: {"fmt": 1}),
    (gio.read_stlist_inputs, lambda: STLIST, lambda: {"fmt": 2}),
    (gio.read_xcordat_inputs, lambda: XCORDATA, lambda: {"tdif_fmt": 12}),
    (gio.read_catalog, lambda: CATALOG, dict),
    (gio.read_clusters, lambda: CLUSTERS, dict),
    (dio.read_stations, lambda: STATION_DAT, dict),
    (dio.read_events, lambda: EVENT_DAT, dict),
    (dio.read_phase, lambda: PHASE_DAT, lambda: {"stations": _stations()}),
    (dio.read_dt_ct, lambda: DT_CT, _events_and_stations),
    (dio.read_dt_cc, lambda: DT_CC, _events_and_stations),
    (dio.read_ph2dt_inp, lambda: PH2DT_INP, dict),
    (dio.read_hypodd_inp, lambda: HYPODD_INP, dict),
    (dio.read_reloc, lambda: RELOC, dict),
    (dio.read_res, lambda: RES, dict),
    (dio.read_sta, lambda: STA, dict),
    (hash_io.read_fpfit_phase, lambda: vendor("hash", "north1.phase"), dict),
    (hash_io.read_scedc_phase, lambda: vendor("hash", "north2.phase"), dict),
    (hash_io.read_amplitudes, lambda: vendor("hash", "north3.amp"), dict),
    (hash_io.read_corrections, lambda: vendor("hash", "north3.statcor"), dict),
    (hash_io.read_reversals, lambda: vendor("hash", "scsn.reverse"), dict),
    (hash_io.read_stations, lambda: vendor("hash", "scsn.stations"), dict),
    (hash_io.read_stations_5char, lambda: vendor("hash", "scsn.stations_5char"), dict),
    (hash_io.read_velocity, lambda: vendor("hash", "vz.socal"), dict),
    (isola_io.read_allstat, lambda: ALLSTAT, dict),
    (isola_io.read_inpinv, lambda: INPINV, dict),
    (isola_io.read_raw, lambda: RAW, dict),
    (isola_io.read_crustal, lambda: CRUSTAL, dict),
    (isola_io.read_inv1, lambda: INV1, dict),
    (isola_io.read_inv3, lambda: INV3, dict),
    (isola_io.read_corr, lambda: CORR, dict),
]


def _hypoinverse_stations():
    s = hio.read_stations(text=vendor("hypoinverse", "testone", "allseed.sta"))
    columns = ("station", "network", "channel", "location")
    columns += ("latitude", "longitude", "elevation")
    return [s[k] for k in columns], {"weight": s["weight"], "component": s["component"]}


def _hypoinverse_delays():
    d = hio.read_delays(text=vendor("hypoinverse", "testone", "gey4.del"))
    return [d["station"], d["network"], d["delay"]], {}


def _ph2dt():
    params = dio.read_ph2dt_inp(text=PH2DT_INP)
    return [params.pop("station_file"), params.pop("phase_file")], params


def _hypodd_inp():
    inp = dio.read_hypodd_inp(text=HYPODD_INP)
    model = [inp["model_top"], inp["model_vp"], inp["model_vs"]]
    return [{"events": "event.dat"}, *model], {"data": "ct"}


def _obs():
    time = np.array([1.7e9, 1.7e9 + 1.5])
    return [["S1", "S2"], ["P", "S"], time, np.array([0.1, 0.2]), [0, 2]], {}


#: (writer, its data and keywords, the reader of the file it writes, and
#: the reader's keywords)
WRITERS = [
    (hio.write_stations, _hypoinverse_stations, hio.read_stations, dict),
    (hio.write_delays, _hypoinverse_delays, hio.read_delays, dict),
    (
        hio.write_crh,
        lambda: (
            list(hio.read_crh(text=vendor("hypoinverse", "testone", "gey.crh"))),
            {},
        ),
        hio.read_crh,
        dict,
    ),
    (hio.write_crt, lambda: ([hio.read_crt(text=crt_text())], {}), hio.read_crt, dict),
    (
        hio.write_archive,
        lambda: (
            [hio.read_archive(text=vendor("hypoinverse", "testone", "testone.arc"))],
            {},
        ),
        hio.read_archive,
        dict,
    ),
    (
        nio.write_control,
        lambda: ([nio.read_control(text=(NLL_DATA / "control.in").read_text())], {}),
        nio.read_control,
        dict,
    ),
    (nio.write_obs, _obs, nio.read_obs, dict),
    (dio.write_stations, lambda: ([_stations()], {}), dio.read_stations, dict),
    (
        dio.write_events,
        lambda: ([dio.read_events(text=EVENT_DAT)], {}),
        dio.read_events,
        dict,
    ),
    (
        dio.write_phase,
        lambda: (list(dio.read_phase(text=PHASE_DAT, stations=_stations())), {}),
        dio.read_phase,
        lambda: {"stations": _stations()},
    ),
    (
        dio.write_dt_ct,
        lambda: ([dio.read_dt_ct(text=DT_CT, **_events_and_stations())], {}),
        dio.read_dt_ct,
        _events_and_stations,
    ),
    (
        dio.write_dt_cc,
        lambda: ([dio.read_dt_cc(text=DT_CC, **_events_and_stations())], {}),
        dio.read_dt_cc,
        _events_and_stations,
    ),
    (dio.write_ph2dt_inp, _ph2dt, dio.read_ph2dt_inp, dict),
    (dio.write_hypodd_inp, _hypodd_inp, dio.read_hypodd_inp, dict),
    (
        isola_io.write_allstat,
        lambda: ([isola_io.read_allstat(text=ALLSTAT)], {}),
        isola_io.read_allstat,
        dict,
    ),
    (
        isola_io.write_inpinv,
        lambda: ([isola_io.read_inpinv(text=INPINV)], {}),
        isola_io.read_inpinv,
        dict,
    ),
    (
        isola_io.write_raw,
        lambda: (
            [isola_io.read_raw(text=RAW)[["n", "e", "z"]].to_numpy().T],
            {"dt": 0.25},
        ),
        isola_io.read_raw,
        dict,
    ),
    (
        isola_io.write_crustal,
        lambda: ([isola_io.read_crustal(text=CRUSTAL)], {}),
        isola_io.read_crustal,
        dict,
    ),
]


def same(a, b) -> None:
    """``a`` and ``b`` hold the same values (NaN equal to NaN)."""
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    elif isinstance(a, EventTables):
        same(a.as_dict(), b.as_dict())
    elif isinstance(a, CrustModel):
        same(a.parameters(), b.parameters())
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            same(x, y)
    elif isinstance(a, (np.ndarray, pd.api.extensions.ExtensionArray)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    else:
        assert a == b or (a != a and b != b)


def _name(func) -> str:
    return f"{func.__module__.rsplit('.', 2)[-2]}.{func.__name__}"


def _public_functions(module):
    return [
        getattr(module, name)
        for name in module.__all__
        if inspect.isfunction(getattr(module, name))
    ]


@pytest.mark.parametrize(
    ("read", "sample", "keywords"), READERS, ids=[_name(r[0]) for r in READERS]
)
def test_readers_take_a_source_or_text(read, sample, keywords, tmp_path):
    text, kw = sample(), keywords()
    want = read(text=text, **kw)
    path = tmp_path / "file"
    path.write_bytes(text.encode())
    for source in (path, str(path), text.encode(), io.BytesIO(text.encode())):
        same(read(source, **kw), want)
    same(read(path=path, **kw), want)
    with pytest.raises(ValueError, match="not both"):
        read(path, text=text, **kw)
    with pytest.raises(ValueError, match="give a file"):
        read(**kw)


@pytest.mark.parametrize(
    ("write", "data", "read", "keywords"), WRITERS, ids=[_name(w[0]) for w in WRITERS]
)
def test_writers_take_data_then_a_path_or_file(write, data, read, keywords, tmp_path):
    args, kw = data()
    path = tmp_path / "file"
    assert write(*args, path, **kw) is None
    out = io.BytesIO()
    assert write(*args, out, **kw) is None
    assert out.getvalue() == path.read_bytes()
    assert write(*args, str(tmp_path / "again"), **kw) is None
    assert (tmp_path / "again").read_bytes() == out.getvalue()
    back = read(path, **keywords())
    same(read(text=out.getvalue().decode(), **keywords()), back)
    # the same data writes the same bytes again
    again = io.BytesIO()
    write(*data()[0], again, **kw)
    assert again.getvalue() == out.getvalue()


def test_every_reader_and_writer_has_the_form():
    """Each public reader and writer of each io module has the documented
    signature, and the tests above cover it."""
    tested = {r[0] for r in READERS} | NOT_ONE_TEXT_FILE
    # binary files, tested in tests/nonlinloc and tests/isola
    binary = {nio.write_scatter, isola_io.write_elemse}
    tested_writers = {w[0] for w in WRITERS} | HYPODD_RESULTS | binary
    for module in PROGRAMS.values():
        for func in _public_functions(module):
            params = list(inspect.signature(func).parameters.values())
            if func.__name__.startswith("read_"):
                assert func in tested, _name(func)
                if func in NOT_ONE_TEXT_FILE:
                    continue
                assert [p.name for p in params[:2]] == ["path", "text"], _name(func)
                assert params[0].default is None
                assert params[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params[1:])
            elif func.__name__.startswith("write_"):
                positional = [
                    p
                    for p in params
                    if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                ]
                assert positional[-1].name == "path", _name(func)
                assert func in tested_writers, _name(func)
            else:
                assert func is hash_io.apply_reversals, _name(func)


def test_programs_expose_io_not_readers():
    """``hypo.io.read_crh``, not ``hypo.read_crh``; HASH's readers left
    ``seis.io``."""
    for package, module in PROGRAMS.items():
        pkg = importlib.import_module(package)
        assert pkg.io is module
        assert "io" in pkg.__all__
        for func in _public_functions(module):
            assert func.__name__ not in pkg.__all__, f"{package}.{func.__name__}"
    assert not hasattr(sio, "hash")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("seis.io.hash")


def test_scatter_is_binary(tmp_path):
    """The binary scatter file takes a path, bytes or a binary file object."""
    samples = np.array([[1.0, 2.0, 3.0, -1.5], [4.0, 5.0, 6.0, -2.5]])
    path = tmp_path / "a.scat"
    assert nio.write_scatter(samples, path, prob_max=1.0) is None
    out = io.BytesIO()
    assert nio.write_scatter(samples, out, prob_max=1.0) is None
    assert out.getvalue() == path.read_bytes()
    want = nio.read_scatter(path)
    for source in (str(path), out.getvalue(), io.BytesIO(out.getvalue())):
        same(nio.read_scatter(source), want)
