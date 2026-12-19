"""``seis.read_inventory``: the Rust StationXML reader against
``obspy.read_inventory`` on ObsPy's bundled files and on documents that
exercise each rule, and the inputs it leaves to ObsPy."""

from __future__ import annotations

import datetime
import gzip
import io
import lzma
import os
import pathlib
import warnings

import obspy
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from inventory_helpers import OBSPY, inventory_of, response, seismometer, stream_of
from lxml import etree
from stationxml_helpers import (
    COORDS,
    HEAD,
    RESPONSE,
    channel,
    compiled_like_obspy,
    corpus_ids,
    document,
    example,
    message,
    network,
    read_both,
    require_corpus,
    same_outcome,
    station,
    stationxml_files,
)

import seis
from seis.inventory import _inventory


def lazy(inv) -> bool:
    return "_lazy" in inv.__dict__ and "_networks" not in inv.__dict__


@pytest.fixture(params=range(len(stationxml_files()) or 1), ids=corpus_ids() or None)
def corpus_file(request):
    require_corpus()
    return stationxml_files()[request.param]


def test_corpus_has_the_stationxml_files():
    require_corpus()
    # ObsPy 1.5.2 bundles 53; every one must be found.
    assert len(stationxml_files()) >= 50


def test_bundled_files_read_like_obspy(corpus_file):
    # Every bundled file takes the Rust path and equals ObsPy's result.
    inv = seis.read_inventory(corpus_file, _strict=True)
    assert lazy(inv)
    same_outcome(corpus_file)


def test_bundled_files_from_bytes_and_file_objects(corpus_file):
    data = pathlib.Path(corpus_file).read_bytes()
    if data.strip().startswith(b"<"):
        same_outcome(data)
    same_outcome(io.BytesIO(data))
    same_outcome(pathlib.Path(corpus_file))
    same_outcome(corpus_file, format="STATIONXML")


def test_synthetic_inventory_of_every_stage_type(tmp_path):
    # Every stage type of the response tests, written by ObsPy.
    from inventory_helpers import (
        coefficients,
        digital_pz,
        digitizer,
        fir,
        gain,
        polynomial,
        pz,
        response_list,
    )

    responses = [
        seismometer(),
        response([pz(), digitizer(), fir(3), fir(4, symmetry="EVEN"), digital_pz(5)]),
        response([coefficients(1), gain(2)]),
        response([response_list(), gain()]),
        response([polynomial()]),
        response([pz(), fir(2, symmetry="ODD")]),
    ]
    st = stream_of(responses)
    inv = inventory_of(st, responses)
    path = tmp_path / "inv.xml"
    inv.write(str(path), format="STATIONXML")
    assert lazy(seis.read_inventory(str(path), _strict=True))
    _, b = same_outcome(str(path))
    assert len(b.get_contents()["channels"]) == len(responses)


def test_documents_read_like_obspy():
    same_outcome(example())
    same_outcome(document(""))
    same_outcome(document(network("A", station("S"))))


# Documents with ObsPy's errors, warnings and edge cases, each read by the
# Rust reader (``rust``) or left to ObsPy.


def extension(inner: str) -> bytes:
    """A network with an element of another namespace holding `inner`."""
    return document(network("A", f"<x:a>{inner}</x:a>")).replace(
        b"<Network ", b'<Network xmlns:x="http://example.com/x" '
    )


CASES = {
    "codes_stripped": (
        True,
        document(
            network(" A ", station(" S ", channel(" HHZ ", " 00 "))).replace(
                'code="A"', 'code=" A "'
            )
        ),
    ),
    "empty_codes": (True, document(network("", station("", channel("", ""))))),
    "dropped_channel": (
        True,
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
        True,
        document(
            network(
                "A",
                station(
                    "S",
                    channel(start="2010-01-01T00:00:00.1234567")
                    + channel(start="garbage")
                    + channel(start="2010-001T00:00:00", end="20120101"),
                ),
            )
        ),
    ),
    "far_dates": (
        True,
        document(network("A", station("S", channel(start="2599-12-31T00:00:00")))),
    ),
    "version_1_0": (
        True,
        document(network("A", station("S", channel()))).replace(
            b'schemaVersion="1.2"', b'schemaVersion="1.0"'
        ),
    ),
    "version_9": (
        True,
        document("").replace(b'schemaVersion="1.2"', b'schemaVersion="9.9"'),
    ),
    "latin_1": (
        True,
        document(network("A", "<Description>café</Description>"))
        .decode()
        .replace("UTF-8", "ISO-8859-1")
        .encode("latin-1"),
    ),
    "custom_namespace": (
        True,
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
        True,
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
    # Left to ObsPy (it warns): a value that is not a number.
    "water_level_warning": (
        False,
        document(network("A", station("S", "<WaterLevel>x</WaterLevel>"))),
    ),
    "source_id_warning": (
        False,
        document(network("A").replace('code="A"', 'code="A" sourceID="nocolon"')),
    ),
    "source_id": (
        True,
        document(network("A").replace('code="A"', 'code="A" sourceID="a:b"')),
    ),
    "identifier_warning": (
        False,
        document(network("A", "<Identifier>nocolon</Identifier>")),
    ),
    "utf16": (False, document("").decode().replace("UTF-8", "UTF-16").encode("utf-16")),
    "no_schema_version": (False, document("").replace(b' schemaVersion="1.2"', b"")),
    # ObsPy raises; seis leaves the document to ObsPy, which raises.
    "no_network_code": (False, document("<Network/>")),
    "no_site": (False, document(network("A", f'<Station code="S">{COORDS}</Station>'))),
    "latitude_out_of_bounds": (False, document(network("A", station("S", lat="91")))),
    "no_source": (False, document("").replace(b"<Source>test</Source>", b"")),
    "bad_created": (
        False,
        document("").replace(b"2020-01-01T00:00:00", b"garbage"),
    ),
    "bad_calibration_date": (
        False,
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
        False,
        document(
            network(
                "A", '<DataAvailability><Extent start="x" end="y"/></DataAvailability>'
            )
        ),
    ),
    "comment_id_beyond_int64": (
        False,
        document(
            network(
                "A", '<Comment id="-9223372036854775809"><Value>x</Value></Comment>'
            )
        ),
    ),
    "comment_in_extension": (False, extension("<!--c-->")),
    "unqualified_element_in_extension": (False, extension('<b xmlns="">1</b>')),
    "fdsn_element_in_extension": (True, extension("<b>1</b>")),
    "extension": (True, extension("<x:b>1</x:b>")),
    "latin1_declared_late": (
        True,
        document(network("A", station("S")))
        .replace(b"site S", "site \u00e9".encode())
        .replace(b"UTF-8", b"ISO-8859-1")
        .replace(b"?>", b" " * 600 + b"?>"),
    ),
    "two_byte_order_marks": (False, b"\xef\xbb\xbf" * 2 + document(network("A"))),
    "not_stationxml": (False, b"<root/>"),
    "not_xml": (False, b"<root"),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_cases_read_like_obspy(name):
    rust, data = CASES[name]
    same_outcome(data)
    same_outcome(io.BytesIO(data))
    if rust:
        assert lazy(seis.read_inventory(data, _strict=True))
    else:
        # (In strict mode the reader's ValueError, or the error ObsPy's
        # functions raise on the header or on dates.)
        errors = (ValueError, AttributeError, TypeError)
        with pytest.raises(errors), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            seis.read_inventory(data, _strict=True)


def test_explicit_format_reads_without_schema_version():
    data = CASES["no_schema_version"][1]
    assert lazy(seis.read_inventory(data, format="stationxml", _strict=True))
    same_outcome(data, format="STATIONXML")


def test_inputs_left_to_obspy(tmp_path, monkeypatch):
    data = example()
    path = tmp_path / "a.xml"
    path.write_bytes(data)
    (tmp_path / "b.xml").write_bytes(data)
    # Several files, other levels: ObsPy, wrapped.
    for args, kwargs in [
        ((str(tmp_path / "*.xml"),), {}),
        ((str(path),), {"level": "channel"}),
        ((str(path), "STATIONXML", "station"), {}),
        ((str(path),), {"format": "STATIONTXT"}),
    ]:
        a, wa, b, wb = read_both(*args, **kwargs)
        assert wa == wb
        if isinstance(a, Exception):
            assert type(b) is type(a) and message(b) == message(a)
        else:
            assert isinstance(b, seis.Inventory) and not lazy(b)
            assert a == b
    # Compressed files of other formats, also where ObsPy does not unpack them.
    buf = io.StringIO()
    part = obspy.read_inventory(io.BytesIO(data)).select(network="XX")
    part.write(buf, "STATIONTXT", level="station")
    text = buf.getvalue().encode()
    want = obspy.read_inventory(io.BytesIO(text))
    for name, compress in (("a.txt.gz", gzip.compress), ("a.txt.xz", lzma.compress)):
        packed = tmp_path / name
        packed.write_bytes(compress(text))
        for source in (str(packed), packed.read_bytes()):
            assert seis.read_inventory(source) == want
    with pytest.raises(ValueError, match=r"a\.txt\.xz is not a valid xz stream"):
        packed.write_bytes(packed.read_bytes()[:-9])
        seis.read_inventory(packed)
    # A single file matched by a pattern takes the Rust path.
    assert lazy(seis.read_inventory(str(tmp_path / "a.x?l"), _strict=True))
    # None: ObsPy's example inventory.
    a, b = same_outcome(None)
    assert not lazy(b)
    # A missing file, a text file object, bytes not starting with "<".
    same_outcome(str(tmp_path / "missing.xml"))
    same_outcome(io.StringIO(data.decode()))
    same_outcome(b"  " + data)
    same_outcome(b"x" + data)
    with pytest.raises(ValueError, match="not read by seis"):
        seis.read_inventory(str(tmp_path / "*.xml"), _strict=True)
    # A directory matched by name, and an unreadable object.
    same_outcome(str(tmp_path))
    same_outcome(object())

    # URLs are ObsPy's (no download here).
    seen = []

    def fake(*args, **kwargs):
        seen.append(args)
        return obspy.Inventory()

    monkeypatch.setattr(obspy, "read_inventory", fake)
    inv = seis.read_inventory("https://example.invalid/inv.xml")
    assert isinstance(inv, seis.Inventory) and seen[0][0].startswith("https://")


def test_file_objects_are_read_from_their_position():
    data = example()
    f = io.BytesIO(b"junk" + data)
    f.seek(4)
    inv = seis.read_inventory(f, _strict=True)
    assert lazy(inv) and f.tell() == len(data) + 4
    # Left to ObsPy, a file object is read again from the same position.
    bad = CASES["water_level_warning"][1]
    f = io.BytesIO(b"junk" + bad)
    f.seek(4)
    with pytest.warns(UserWarning, match="could not be converted"):
        inv = seis.read_inventory(f)
    assert isinstance(inv, seis.Inventory) and not lazy(inv)


def test_leniency_is_documented():
    # A name lxml refuses inside an element the reader does not keep: the
    # reader reads the document, ObsPy refuses it, and building the
    # network's ObsPy object raises lxml's error.
    data = document(network("A", "<Description><a\u00d7/></Description>"))
    with pytest.raises(etree.XMLSyntaxError):
        obspy.read_inventory(io.BytesIO(data), format="STATIONXML")
    inv = seis.read_inventory(data, _strict=True)
    assert len(inv) == 1 and inv.get_contents()["networks"] == ["A"]
    with pytest.raises(etree.XMLSyntaxError):
        len(inv.networks)


def test_dropped_channel_warns_once_at_read():
    data = CASES["dropped_channel"][1]
    with pytest.warns(UserWarning, match="does not have a complete set") as w:
        inv = seis.read_inventory(data)
    assert len(w) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert inv[0][0].channels == []


def test_seis_exports():
    assert seis.Inventory is _inventory.Inventory
    assert seis.read_inventory is _inventory.read_inventory
    with pytest.raises(AttributeError):
        seis.no_such_name  # noqa: B018


def test_obspy_data_is_bundled():
    assert os.path.isdir(OBSPY)
    assert HEAD.startswith("<?xml")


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
    st.sampled_from(["2010-01-01", "2010-001", "bad", "2010-01-01T00:00:00Z"]),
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


@given(documents())
@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_generated_documents_read_like_obspy(data):
    a, _ = same_outcome(data)
    if isinstance(a, Exception):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lazy = seis.read_inventory(data)
    if "_lazy" in lazy.__dict__:
        compiled_like_obspy(a, lazy, [(None, None), (2, None), (1, 1)])
