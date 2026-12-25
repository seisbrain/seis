"""
CSV and Parquet tables: station tables, events or picks, differential times and 1D
velocity models.

- CSV is UTF-8 with a header line, comma separated, ``\\n`` line endings, no index
  column; a missing number is an empty field. Spaces after a comma don't count. A
  field cannot hold a carriage return (it would read back as a line end). Every column
  is read as text first, so that codes such as location ``"00"`` and network
  ``"NA"`` stay text (pandas' own ``read_csv`` makes them ``0`` and NaN), and
  numbers are written with every digit.
- Parquet keeps the column types.

The columns of each kind:

- stations: ``network``, ``station``, ``latitude``, ``longitude``,
  ``elevation`` (m), optionally ``location``, ``channel`` and ``depth``
  (m, burial depth): a channel table
  (`seis.core.stations.channel_table()`).
- events: a table of picks if there is a column ``station``, else of events, with
  the columns that `seis.core.to_tables()` takes. They are only read, and a CSV
  file is known by its extension or by ``file_format``.
- differential times: ``event_id_1``, ``event_id_2``, ``network``,
  ``station``, ``phase``, ``dt`` (s), for HypoDD ``weight`` and ``kind``,
  optionally ``location``, ``channel``, ``cc`` and
  ``origin_time_correction`` (s), and the provenance columns
  ``pick_id_1``, ``pick_id_2``, ``travel_time_1``, ``travel_time_2`` (s),
  ``lag`` (s) and ``n_components`` where present
  (`seis.locate.check_differential_times()`; the
  [io guide](../user-guide/io.qmd#differential-times)). Other columns are
  not kept.
- 1D velocity models (`seis.core.velocity.layered_model()`): ``depth`` (m,
  top of each layer), ``vp``, ``vs`` (m/s; or
  the option ``vp_vs_ratio``), optionally ``density`` (kg/m³), ``qp`` and
  ``qs``, one row per layer. Other columns are not kept, nor is the model's
  ``name`` in CSV.
"""

from __future__ import annotations

import csv
import io
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa

from seis._seis import common as _common
from seis.core._relative import DT_REQUIRED, check_differential_times
from seis.core.stations import channel_table
from seis.core.velocity import (
    _LAYER_COLUMNS,
    _OPTIONAL_LAYER_COLUMNS,
    _with_vs,
    check_layered_model,
    require_1d,
)
from seis.io._format import Format
from seis.io._source import PREFIX, Source, write_bytes, write_text

#: Columns that tell a table of each kind, and the numeric columns of those that
#: `_to_kind()` reads (`seis.io._api._read()` those of stations and events).
_REQUIRED = {
    "stations": ("network", "station", "latitude", "longitude", "elevation"),
    "differential_times": tuple(DT_REQUIRED),
    "velocity_model": ("depth", "vp"),  # (and vs, or vp_vs_ratio)
}
_NUMERIC = {
    "differential_times": (
        "dt",
        "weight",
        "cc",
        "origin_time_correction",
        "travel_time_1",
        "travel_time_2",
        "lag",
        "n_components",
    ),
    "velocity_model": (*_LAYER_COLUMNS, *_OPTIONAL_LAYER_COLUMNS),
}


def _csv(src: Source) -> pd.DataFrame:
    """A CSV table, every column as text."""
    # index_col=False: a row with more fields than the header is an error,
    # never pandas' guess that the first column is an index
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            text = io.StringIO(src.text())
            return pd.read_csv(
                text, dtype=str, na_filter=False, index_col=False, skipinitialspace=True
            )
    except (ValueError, pd.errors.ParserWarning) as e:
        # (pandas' ParserError and EmptyDataError are ValueErrors)
        raise ValueError(f"{src.name}: not a CSV table: {e}") from e


def _parquet(src: Source) -> pd.DataFrame:
    """A Parquet table, its columns as stored."""
    data = src.path if src.path is not None else io.BytesIO(src.data())
    try:
        table = pd.read_parquet(data)
        # Arrow-backed text is checked lazily: invalid UTF-8 would raise
        # pyarrow's ArrowException at the first use of the column
        for name in table.columns:
            values = table[name].array
            if hasattr(values, "__arrow_array__"):
                pa.array(values).validate(full=True)
    except Exception as e:  # (pyarrow, and pandas on bad metadata, raise many kinds)
        raise ValueError(f"{src.name}: not a Parquet table: {e}") from e
    return table


# ------------------------------------------------------------------- kinds


def _numbers(df: pd.DataFrame, kind: str, name: str) -> pd.DataFrame:
    """The numeric columns of a CSV table as float64 (empty fields NaN)."""
    df = df.copy()
    for col in _NUMERIC[kind]:
        if col in df.columns and df[col].dtype == "str":
            values = df[col].str.strip()
            try:
                number = pd.to_numeric(values.where(values != "", np.nan))
            except (TypeError, ValueError) as e:
                raise ValueError(f"{name}: column {col!r}: {e}") from e
            df[col] = number.astype("float64")
    return df


def read_layers(src: Source, file_format: str) -> pd.DataFrame:
    """The table of a velocity model in a ``csv`` or ``parquet`` file, as it would
    be given in memory: with or without ``vs``, and not checked."""
    layers = {"csv": _csv, "parquet": _parquet}[file_format](src)
    return _numbers(layers, "velocity_model", src.name)


def _to_kind(df: pd.DataFrame, kind: str, name: str, vp_vs_ratio=None):
    """A table read from ``name`` as the shared type of ``kind``, one of stations or
    events as it is, but empty text is missing: an event may have no origin. A velocity
    model without ``vs`` needs ``vp_vs_ratio``."""
    if kind not in _NUMERIC:
        return df.assign(**df.select_dtypes("str").replace("", None))
    df = _numbers(df, kind, name)
    try:
        if kind == "differential_times":
            return check_differential_times(df)
        return check_layered_model(_with_vs(df, vp_vs_ratio))
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name}: {e}") from e


def _from_kind(data, kind: str) -> pd.DataFrame:
    """The table of ``data`` of ``kind`` (the inverse of `_to_kind()`)."""
    if kind == "stations":
        return channel_table(data)
    if kind == "differential_times":
        return check_differential_times(data)
    require_1d(data, "a table", "write 3D models as netcdf or zarr")
    return check_layered_model(data)


def _sniff_csv(src: Source, kind: str | None) -> bool:
    """A header line (in the first 64 KiB, which hold no NUL byte) naming
    the columns of ``kind``, or of any table kind for ``None``. Only the
    header is looked at: the data rows (whose quoted fields may span
    lines) are the reader's."""
    head = src.prefix()
    if b"\x00" in head:
        return False
    text = _common.decode_text(head)
    line, newline, _ = text.partition("\n")
    if "," not in line or not (newline or len(head) < PREFIX):
        return False
    columns = set(next(csv.reader([line], skipinitialspace=True)))
    kinds = _KINDS if kind is None else (kind,)
    return any(set(_REQUIRED[k]) <= columns for k in kinds if k in _REQUIRED)


def _read_csv(src: Source, kind: str, vp_vs_ratio=None):
    return _to_kind(_csv(src), kind, src.name, vp_vs_ratio)


def _write_csv(data, dest, kind: str) -> None:
    text = _from_kind(data, kind).to_csv(index=False, lineterminator="\n")
    if "\r" in text:
        raise ValueError(
            "a field or column name holds a carriage return, which a CSV file "
            "cannot keep (it reads back as a line end); write Parquet"
        )
    write_text(dest, text)


def _read_parquet(src: Source, kind: str, vp_vs_ratio=None):
    return _to_kind(_parquet(src), kind, src.name, vp_vs_ratio)


def _write_parquet(data, dest, kind: str) -> None:
    buf = io.BytesIO()
    _from_kind(data, kind).to_parquet(buf, index=False)
    write_bytes(dest, buf.getvalue())


_KINDS = ("stations", "differential_times", "velocity_model")

_FORMATS = (
    Format(
        name="csv",
        description="CSV table (UTF-8, header line, comma separated)",
        reads=(*_KINDS, "events"),
        writes=_KINDS,
        read=_read_csv,
        write=_write_csv,
        sniff=_sniff_csv,
        extensions=(".csv",),
        read_options=("vp_vs_ratio",),
    ),
    Format(
        name="parquet",
        description="Apache Parquet table",
        reads=(*_KINDS, "events"),
        writes=_KINDS,
        read=_read_parquet,
        write=_write_parquet,
        sniff=lambda src, kind: src.prefix().startswith(b"PAR1"),
        extensions=(".parquet", ".pq"),
        read_options=("vp_vs_ratio",),
    ),
)
