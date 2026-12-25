"""
Hypothesis fuzzing of seis.io dispatch and its source layer: any bytes,
text, encoding, line endings and compression through every reader must
raise ``ValueError``/``TypeError`` (``FormatError`` included) or succeed,
never crash; valid content perturbed in what the source layer normalizes
(line endings, byte order mark, compression) must read the same.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from io_helpers import (
    HAS_HDF5,
    HAS_ZARR,
    differential_times,
    model_1d,
    model_3d,
    stations,
)
from shared import layers_dataset

import seis.io as sio
from seis.core.stations import channel_table
from seis.io import _registry, _source
from seis.io._format import KINDS

READERS = {
    "stations": sio.read_stations,
    "events": sio.read_events,
    "differential_times": sio.read_differential_times,
    "velocity_model": sio.read_velocity_model,
    "grid": sio.read_grid,
}
COMPRESSIONS = [None, "gzip", "bz2", "xz", *(["zstd"] if _source._zstd() else [])]


def _valid_files() -> list[bytes]:
    """Valid files of several formats, to truncate, splice and flip."""
    out = []
    for fmt in ("csv", "parquet"):
        buf = io.BytesIO()
        sio.write_stations(stations(), buf, file_format=fmt)
        out.append(buf.getvalue())
        buf = io.BytesIO()
        sio.write_differential_times(differential_times(), buf, file_format=fmt)
        out.append(buf.getvalue())
    buf = io.BytesIO()
    sio.write_stations(stations(), buf, file_format="stationxml")
    out.append(buf.getvalue())
    out.append(model_1d().to_csv(index=False).encode())
    out.append(bytes(layers_dataset(model_1d()).to_netcdf(engine="scipy")))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.nc"
        sio.write_velocity_model(model_3d(), path)
        out.append(path.read_bytes())
    return out


VALID = _valid_files()


@st.composite
def contents(draw) -> bytes:
    """Random bytes, or a valid file truncated, spliced or with flipped
    bytes, optionally compressed."""
    how = draw(st.sampled_from(["random", "truncate", "splice", "flip"]))
    if how == "random":
        data = draw(st.binary(max_size=256))
    else:
        data = draw(st.sampled_from(VALID))
        cut = draw(st.integers(0, len(data)))
        if how == "truncate":
            data = data[:cut]
        elif how == "splice":
            data = data[:cut] + draw(st.binary(max_size=64)) + data[cut:]
        else:
            flips = draw(st.lists(st.integers(0, max(len(data) - 1, 0)), max_size=8))
            arr = bytearray(data)
            for i in flips:
                if arr:
                    arr[i] ^= 0xFF
            data = bytes(arr)
    compression = draw(st.sampled_from(COMPRESSIONS))
    if compression is not None:
        data = _source.compress(data, compression)
        if draw(st.booleans()):  # a broken stream
            data = data[: draw(st.integers(0, len(data)))]
    return data


def _formats_of(kind: str) -> list[str | None]:
    return [None, *(f.name for f in _registry.all_formats() if kind in f.reads)]


def _call(reader, *args, **kwargs):
    """Call a reader: ValueError/TypeError or a result, never anything else
    (ImportError only for the optional extra when it is not installed)."""
    allowed: tuple[type[BaseException], ...] = (ValueError, TypeError)
    if not (HAS_HDF5 and HAS_ZARR):
        allowed = (*allowed, ImportError)
    try:
        out = reader(*args, **kwargs)
    except allowed:
        return None
    close = getattr(out, "close", None)
    if callable(close):
        close()
    return out


FAST = ("stations", "differential_times", "velocity_model", "grid")


@pytest.mark.parametrize("kind", FAST)
@settings(max_examples=150, deadline=None)
@given(data=contents(), choice=st.integers(0, 10))
def test_readers_take_any_bytes(kind, data, choice):
    formats = _formats_of(kind)
    fmt = formats[choice % len(formats)]
    if fmt in ("stationxml",) and not data.lstrip().startswith(b"<"):
        fmt = None  # (any of ObsPy's formats)
    _call(READERS[kind], data, fmt)


@settings(max_examples=25, deadline=None)
@given(data=contents())
def test_event_readers_take_any_bytes(data):
    # (content no seis format recognizes goes through ObsPy's detection)
    _call(sio.read_events, data)
    _call(sio.read_events, data, "quakeml")


@settings(max_examples=100, deadline=None)
@given(text=st.text(max_size=200), kind=st.sampled_from(FAST[:3]))
def test_readers_take_any_text(text, kind):
    _call(READERS[kind], text=text)
    _call(READERS[kind], text=text, file_format="csv")


@settings(max_examples=100, deadline=None)
@given(data=contents(), kind=st.sampled_from([None, *KINDS]))
def test_detection_takes_any_bytes(data, kind):
    try:
        name = sio.detect_format(data, kind)
    except ValueError:
        return
    assert name in {f.name for f in _registry.all_formats()}


@settings(max_examples=50, deadline=None)
@given(
    source=st.one_of(
        st.text(max_size=20),
        st.integers(),
        st.none(),
        st.lists(st.integers(), max_size=3),
        st.binary(max_size=20).map(io.BytesIO),
        st.text(max_size=20).map(io.StringIO),
    ),
    format=st.one_of(st.none(), st.text(max_size=12), st.integers()),
)
def test_dispatch_takes_any_arguments(source, format):
    """Odd sources and format names: a path that does not exist is an
    OSError, everything else ValueError/TypeError or a result."""
    for reader in (sio.read_stations, sio.read_differential_times, sio.read_grid):
        try:
            _call(reader, source, format)
        except OSError:
            assert isinstance(source, str)


# --------------------------------------------- the success path, perturbed


@st.composite
def perturbed(draw, data: bytes) -> bytes:
    """Valid text content with its line endings changed, a byte order mark,
    and compression: everything the source layer must undo."""
    ending = draw(st.sampled_from([b"\n", b"\r\n", b"\r"]))
    data = data.replace(b"\n", ending)
    if draw(st.booleans()):
        data = b"\xef\xbb\xbf" + data
    compression = draw(st.sampled_from(COMPRESSIONS))
    return data if compression is None else _source.compress(data, compression)


# (CSV writers refuse a carriage return: it would read back as a line end)
_TEXT = st.text(
    st.characters(blacklist_categories=("Cs",), blacklist_characters="\r"),
    max_size=8,
)


@settings(max_examples=100, deadline=None, derandomize=True)
@given(data=st.data())
def test_valid_tables_read_the_same_however_encoded(data):
    for kind, sample, reader in (
        ("stations", stations(), sio.read_stations),
        ("differential_times", differential_times(), sio.read_differential_times),
    ):
        buf = io.BytesIO()
        sample.to_csv(buf, index=False)
        want = reader(buf.getvalue(), "csv")
        got = reader(data.draw(perturbed(buf.getvalue())), "csv")
        pd.testing.assert_frame_equal(got, want, obj=kind)


@settings(
    max_examples=50,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    codes=st.lists(st.tuples(_TEXT, _TEXT, _TEXT, _TEXT), min_size=1, max_size=6),
    coords=st.lists(
        st.floats(allow_nan=False, allow_infinity=False, width=64), min_size=3
    ),
)
def test_any_station_codes_round_trip_through_csv(codes, coords):
    """Codes of any text (commas, quotes, newlines, "NA", "00", "") and
    any finite coordinates write and read back exactly, latitudes up to the poles.
    Only spaces at the start of a code are lost."""
    codes = [[code.lstrip(" ") for code in row] for row in codes]
    df = pd.DataFrame(
        codes, columns=["network", "station", "location", "channel"]
    ).drop_duplicates(ignore_index=True)
    n = len(df)
    values = np.resize(np.asarray(coords), (4, n))
    df = df.assign(
        latitude=np.clip(values[0], -90.0, 90.0),
        longitude=values[1],
        elevation=values[2],
        depth=values[3],
    )
    buf = io.BytesIO()
    sio.write_stations(df, buf, file_format="csv")
    got = sio.read_stations(buf.getvalue(), "csv")
    pd.testing.assert_frame_equal(got, channel_table(df))


def test_netcdf_garbage_raises_value_error():
    for data in (
        b"CDF\x01",
        b"CDF\x02" + b"\xff" * 40,
        b"\x89HDF\r\n\x1a\n" + bytes(64),
    ):
        if data.startswith(b"\x89HDF") and not HAS_HDF5:
            continue
        with pytest.raises(ValueError, match="not a readable"):
            sio.read_grid(data, "netcdf")
