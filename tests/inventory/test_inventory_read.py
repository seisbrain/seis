"""`seis.read_inventory`: the Rust StationXML reader against
``obspy.read_inventory`` on documents that exercise each rule and on generated
ones, and the files that are left to ObsPy."""

from __future__ import annotations

import datetime
import gzip
import io
import lzma
import pathlib
import warnings

import obspy
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import example as with_example
from hypothesis import strategies as st
from inventory_helpers import (
    coefficients,
    digital_pz,
    digitizer,
    fir,
    gain,
    inventory_of,
    polynomial,
    pz,
    response,
    response_list,
    seismometer,
    stream_of,
)
from stationxml_helpers import (
    COORDS,
    FILES,
    RESPONSE,
    assert_same_channels,
    channel,
    document,
    example,
    network,
    station,
)

import seis
from seis.io import _obspy
from seis.warnings import AdjustedWarning, MissingStationWarning


def test_obspys_files_are_there():
    assert len(FILES) >= 50


def test_every_stage_type(tmp_path):
    """Every stage type of the response tests, written by ObsPy."""
    responses = [
        seismometer(),
        response([pz(), digitizer(), fir(3), fir(4, symmetry="EVEN"), digital_pz(5)]),
        response([coefficients(1), gain(2)]),
        response([response_list(), gain()]),
        response([polynomial()]),
        response([pz(), fir(2, symmetry="ODD")]),
    ]
    inv = inventory_of(stream_of(responses), responses)
    inv.write(str(tmp_path / "inv.xml"), format="STATIONXML")
    want = obspy.read_inventory(str(tmp_path / "inv.xml"))
    got = seis.read_inventory(tmp_path / "inv.xml")
    assert_same_channels(got, want)
    assert got.to_obspy() == want


# Documents with ObsPy's errors, warnings and edge cases. ``reads`` says who
# does: both, ObsPy alone (seis then reads what ObsPy writes of it), seis alone
# (it does not check what it does not keep) or neither (a text of the error).


def extension(inner: str) -> bytes:
    """A network with an element of another namespace holding `inner`."""
    return document(network("A", f"<x:a>{inner}</x:a>")).replace(
        b"<Network ", b'<Network xmlns:x="http://example.com/x" '
    )


CASES = {
    "codes_stripped": (
        "both",
        document(
            network(" A ", station(" S ", channel(" HHZ ", " 00 "))).replace(
                'code="A"', 'code=" A "'
            )
        ),
    ),
    "empty_codes": ("both", document(network("", station("", channel("", ""))))),
    "dropped_channel": (
        "both",
        document(
            network(
                "A",
                station(
                    "S",
                    '<Channel code="C" locationCode="00"><Latitude>1</Latitude>'
                    "</Channel><Channel/>",
                ),
            )
        ),
    ),
    "text_dates": (
        "both",
        document(
            network(
                "A",
                station(
                    "S",
                    channel(start="2010-01-01T00:00:00.1234567")
                    + channel(start="garbage")
                    + channel(start="2010-01-01T00:00:00+01:00", end=" 2012-01-01 "),
                ),
            )
        ),
    ),
    "far_dates": (
        "both",
        document(network("A", station("S", channel(start="2599-12-31T00:00:00")))),
    ),
    "version_1_0": (
        "both",
        document(network("A", station("S", channel()))).replace(
            b'schemaVersion="1.2"', b'schemaVersion="1.0"'
        ),
    ),
    "version_9": (
        "both",
        document("").replace(b'schemaVersion="1.2"', b'schemaVersion="9.9"'),
    ),
    "latin_1": (
        "both",
        document(network("A", "<Description>café</Description>"))
        .decode()
        .replace("UTF-8", "ISO-8859-1")
        .encode("latin-1"),
    ),
    "custom_namespace": (
        "both",
        document(
            network(
                "A",
                station(
                    "S",
                    channel(
                        inner=RESPONSE.replace(
                            "<Response>",
                            '<Response xmlns:q="urn:q" q:a="1"><q:b>2</q:b>',
                        )
                    ),
                ),
            )
        ),
    ),
    "polynomial_response": (
        "both",
        document(
            network(
                "A",
                station(
                    "S",
                    channel(
                        inner="<Response><InstrumentPolynomial><InputUnits><Name>V</Name>"
                        "</InputUnits><OutputUnits><Name>C</Name></OutputUnits>"
                        "<ApproximationType>MACLAURIN</ApproximationType>"
                        "<Coefficient>1</Coefficient><Coefficient>2</Coefficient>"
                        "</InstrumentPolynomial></Response>"
                    ),
                ),
            )
        ),
    ),
    # ObsPy warns of these.
    "water_level_warning": (
        "both",
        document(network("A", station("S", "<WaterLevel>x</WaterLevel>"))),
    ),
    "source_id_warning": (
        "both",
        document(network("A").replace('code="A"', 'code="A" sourceID="nocolon"')),
    ),
    "source_id": (
        "both",
        document(network("A").replace('code="A"', 'code="A" sourceID="a:b"')),
    ),
    "identifier_warning": (
        "both",
        document(network("A", "<Identifier>nocolon</Identifier>")),
    ),
    "utf16": (
        "obspy",
        document("").decode().replace("UTF-8", "UTF-16").encode("utf-16"),
    ),
    "no_schema_version": ("seis", document("").replace(b' schemaVersion="1.2"', b"")),
    "no_network_code": ("<Network> without code", document("<Network/>")),
    "no_site": (
        "Station without Site",
        document(network("A", f'<Station code="S">{COORDS}</Station>')),
    ),
    "latitude_out_of_bounds": (
        "Latitude = 91 is out of bounds",
        document(network("A", station("S", lat="91"))),
    ),
    "no_source": ("seis", document("").replace(b"<Source>test</Source>", b"")),
    "bad_created": (
        "seis",
        document("").replace(b"2020-01-01T00:00:00", b"garbage"),
    ),
    "bad_calibration_date": (
        "seis",
        document(
            network(
                "A",
                station(
                    "S",
                    channel(
                        inner="<Sensor><CalibrationDate>x</CalibrationDate></Sensor>"
                    ),
                ),
            )
        ),
    ),
    "bad_extent": (
        "seis",
        document(
            network(
                "A", '<DataAvailability><Extent start="x" end="y"/></DataAvailability>'
            )
        ),
    ),
    "comment_id_beyond_int64": (
        "seis",
        document(
            network(
                "A", '<Comment id="-9223372036854775809"><Value>x</Value></Comment>'
            )
        ),
    ),
    "comment_in_extension": ("seis", extension("<!--c-->")),
    "unqualified_element_in_extension": ("seis", extension('<b xmlns="">1</b>')),
    "fdsn_element_in_extension": ("both", extension("<b>1</b>")),
    "extension": ("both", extension("<x:b>1</x:b>")),
    "latin1_declared_late": (
        "both",
        document(network("A", station("S")))
        .replace(b"site S", "site \u00e9".encode())
        .replace(b"UTF-8", b"ISO-8859-1")
        .replace(b"?>", b" " * 600 + b"?>"),
    ),
    "two_byte_order_marks": (
        "Unknown format for file",
        b"\xef\xbb\xbf" * 2 + document(network("A")),
    ),
    "not_stationxml": ("Unknown format for file", b"<root/>"),
    "not_xml": ("Unknown format for file", b"<root"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_cases(name, monkeypatch):
    reads, data = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            want = obspy.read_inventory(io.BytesIO(data))
        except Exception:
            want = None
        assert (want is None) == (reads not in ("both", "obspy"))
        if reads not in ("both", "obspy", "seis"):
            with pytest.raises(ValueError, match=reads):
                seis.read_inventory(data)
            return
        assert want is None or seis.read_inventory(data).to_obspy() == want
        with monkeypatch.context() as m:
            m.setattr(_obspy, "installed", lambda: False)
            if reads == "obspy":
                with pytest.raises(ValueError, match="not installed"):
                    seis.read_inventory(data)
                return
            got = seis.read_inventory(data)
    if want is not None:
        assert_same_channels(got, want)


def test_sources(tmp_path):
    data = example()
    path = tmp_path / "a.xml"
    path.write_bytes(data)
    want = seis.read_inventory(data)
    (tmp_path / "a.xml.gz").write_bytes(gzip.compress(data))
    (tmp_path / "a.xml.xz").write_bytes(lzma.compress(data))
    file = io.BytesIO(b"junk" + data)
    file.seek(4)
    for source in (
        *(str(path), path, pathlib.Path(f"{path}.gz"), str(path) + ".xz"),
        *(io.BytesIO(data), file, gzip.compress(data)),
    ):
        assert seis.read_inventory(source) == want
    assert seis.read_inventory(path, file_format="stationxml") == want
    with pytest.raises(FileNotFoundError):
        seis.read_inventory(tmp_path / "missing.xml")
    with pytest.raises(TypeError):
        seis.read_inventory(object())


def test_a_format_named_is_not_checked():
    data = CASES["no_schema_version"][1]
    inv = seis.read_inventory(data, file_format="stationxml")
    assert inv.to_obspy() == seis.read_inventory(data).to_obspy()


def test_dropped_channels_are_warned_of():
    data = CASES["dropped_channel"][1]
    with pytest.warns(MissingStationWarning, match="without a latitude") as w:
        inv = seis.read_inventory(data)
    assert len(w) == 1 and w[0].filename == __file__
    assert inv.channels.empty and len(inv.stations) == 1


def test_dates_that_are_none_are_warned_of():
    sta = station("S", channel(start="2010-02-30", end="2010-001"))
    data = document(network("A", sta.replace("2000-01-01T00:00:00", "soon")))
    with pytest.warns(AdjustedWarning) as w:
        inv = seis.read_inventory(data)
    assert [str(x.message) for x in w] == [
        "3 value(s) are not what the file format allows and are read as missing: "
        "startDate 'soon' of S, startDate '2010-02-30' of S.00.HHZ, endDate "
        "'2010-001' of S.00.HHZ"
    ]
    assert w[0].filename == __file__
    assert inv.channels[["time_min", "time_max"]].isna().all(axis=None)


# --------------------------------------------------------------------------
# generated documents
# --------------------------------------------------------------------------

NUMBERS = st.one_of(
    st.floats(allow_nan=False, allow_infinity=False, width=64).map(repr),
    st.integers(-400, 400).map(str),
    st.sampled_from(
        ["1e3", " 2 ", "+.5", "-0", "1_0", "0x1", "", "nan", "inf", "1.5E-3"]
    ),
)
DATES = st.one_of(
    st.datetimes(
        min_value=datetime.datetime(1900, 1, 1),
        max_value=datetime.datetime(2100, 1, 1),
    ).map(lambda d: d.isoformat()),
    st.sampled_from(
        ["2010-01-01", "bad", "2010-01-01T00:00:00Z", "2010-01-01T00:00:00+01:00"]
    ),
)
# (Mostly valid, so that most documents are read in Rust.)
BOUNDED = st.one_of(*[st.floats(-80, 80).map(repr)] * 3, NUMBERS)
CODES = st.text(alphabet="ABZ09 ._*?", max_size=4)
PZ_TYPES = ["LAPLACE (RADIANS/SECOND)", "laplace (hz)", "DIGITAL (Z-TRANSFORM)", "FOO"]


@st.composite
def stages(draw) -> str:
    out = []
    for n in range(1, draw(st.integers(0, 4)) + 1):
        units = (
            "<InputUnits><Name>M/S</Name></InputUnits>"
            "<OutputUnits><Name>V</Name></OutputUnits>"
        )
        kind = draw(st.sampled_from(["pz", "cf", "fir", "list", "poly", "gain"]))
        if kind == "pz":
            transfer = draw(st.sampled_from(PZ_TYPES))
            body = (
                f"<PolesZeros>{units}<PzTransferFunctionType>{transfer}"
                f"</PzTransferFunctionType><NormalizationFactor>{draw(NUMBERS)}"
                f"</NormalizationFactor><NormalizationFrequency>1</NormalizationFrequency>"
                f"<Zero><Real>{draw(NUMBERS)}</Real><Imaginary>0</Imaginary></Zero>"
                f"<Pole><Real>-1</Real><Imaginary>{draw(NUMBERS)}</Imaginary></Pole>"
                "</PolesZeros>"
            )
        elif kind == "cf":
            body = (
                f"<Coefficients>{units}<CfTransferFunctionType>DIGITAL"
                f"</CfTransferFunctionType><Numerator>{draw(NUMBERS)}</Numerator>"
                "</Coefficients>"
            )
        elif kind == "fir":
            sym = draw(st.sampled_from(["NONE", "EVEN", "ODD", "X"]))
            body = (
                f"<FIR>{units}<Symmetry>{sym}</Symmetry><NumeratorCoefficient>"
                f"{draw(NUMBERS)}</NumeratorCoefficient></FIR>"
            )
        elif kind == "list":
            body = (
                f"<ResponseList>{units}<ResponseListElement><Frequency>1</Frequency>"
                f"<Amplitude>{draw(NUMBERS)}</Amplitude><Phase>{draw(NUMBERS)}</Phase>"
                "</ResponseListElement></ResponseList>"
            )
        elif kind == "poly":
            body = (
                f"<Polynomial>{units}<ApproximationType>MACLAURIN</ApproximationType>"
                "<FrequencyLowerBound>0</FrequencyLowerBound><FrequencyUpperBound>1"
                "</FrequencyUpperBound><ApproximationLowerBound>0"
                "</ApproximationLowerBound><ApproximationUpperBound>1"
                "</ApproximationUpperBound><MaximumError>0</MaximumError>"
                f'<Coefficient number="0">{draw(NUMBERS)}</Coefficient></Polynomial>'
            )
        else:
            body = ""
        decimation = draw(st.sampled_from(["", "<Decimation><InputSampleRate>100"
            "</InputSampleRate><Factor>1</Factor><Offset>0</Offset><Delay>0</Delay>"
            "<Correction>0</Correction></Decimation>", "<Decimation><InputSampleRate>"
            "100</InputSampleRate></Decimation>"]))  # fmt: skip
        gain = (
            f"<StageGain><Value>{draw(NUMBERS)}</Value><Frequency>1</Frequency></StageGain>"
            if draw(st.booleans())
            else ""
        )
        out.append(f'<Stage number="{n}">{body}{decimation}{gain}</Stage>')
    sens = (
        f"<InstrumentSensitivity><Value>{draw(NUMBERS)}</Value><Frequency>1"
        "</Frequency><InputUnits><Name>M/S</Name></InputUnits><OutputUnits>"
        "<Name>C</Name></OutputUnits></InstrumentSensitivity>"
        if draw(st.booleans())
        else ""
    )
    return f"<Response>{sens}{''.join(out)}</Response>"


@st.composite
def documents(draw) -> bytes:
    nets = []
    for _ in range(draw(st.integers(0, 2))):
        stas = []
        for _ in range(draw(st.integers(0, 2))):
            chas = []
            for _ in range(draw(st.integers(0, 3))):
                inner = draw(stages()) if draw(st.booleans()) else ""
                end = draw(st.one_of(st.none(), DATES))
                cha = channel(
                    draw(CODES), draw(CODES), draw(DATES), end, inner,
                    draw(BOUNDED),
                )  # fmt: skip
                azimuth = draw(st.one_of(st.floats(0, 360).map(repr), NUMBERS))
                cha = cha.replace(
                    "<Azimuth>0</Azimuth>", f"<Azimuth>{azimuth}</Azimuth>"
                )
                chas.append(cha)
            stas.append(station(draw(CODES), "".join(chas), lat=draw(BOUNDED)))
        nets.append(network(draw(CODES), "".join(stas)))
    return document("".join(nets))


def left_to_obspy(inner: str) -> bytes:
    """A document with a number that ObsPy only warns of, so that it reads it."""
    cha = channel(inner=inner).replace("<Azimuth>0<", "<Azimuth>0x1<")
    return document(network("XX", station("AAA", cha)))


@given(documents())
@with_example(left_to_obspy(RESPONSE.replace("<Imaginary>1<", "<Imaginary>nan<")))
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_generated_documents(data):
    """What ObsPy reads seis reads as ObsPy does, and every response has a
    spectrum or an error with the channel's id."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            want = obspy.read_inventory(io.BytesIO(data))
        except Exception:
            want = None
        try:
            inv = seis.read_inventory(data)
        except ValueError:
            assert want is None
            return
        if want is not None:
            assert_same_channels(inv, want)
        for seed_id in {".".join(row) for row in inv.channels.iloc[:, :4].values}:
            if seed_id.count(".") != 3:
                continue  # (a code with a point)
            try:
                inv.get_response(seed_id).spectrum([1.0], output="DEF")
            except ValueError as e:
                assert str(e).startswith(f"{seed_id}: ")
