"""
CSV and Parquet tables: station tables, differential times and 1D velocity
models.

The kind readers (`seis.io.read_stations()`,
`seis.io.read_differential_times()`,
`seis.io.read_velocity_model()`) convert a table to the kind's shared
type; the functions here read and write the tables themselves, losslessly:

- CSV is UTF-8 with a header line, comma separated, ``\\n`` line endings,
  no index column; a missing number is an empty field. A field cannot
  hold a carriage return (it would read back as a line end). `read_csv()`
  returns every column as text (pandas ``str``) exactly as in the file, so
  codes such as location ``"00"`` and network ``"NA"`` stay text (pandas'
  own ``read_csv`` makes them ``0`` and NaN); the kind readers convert the
  numeric columns.
- Parquet keeps the column types (`read_parquet()` returns them as
  stored).

The columns of each kind:

- stations: ``network``, ``station``, ``latitude``, ``longitude``,
  ``elevation`` (m), optionally ``location``, ``channel`` and ``depth``
  (m, burial depth): a channel table
  (`seis.core.stations.channel_table()`).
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
  top of each layer; a file may call it ``top``), ``vp``, ``vs`` (m/s),
  optionally ``density`` (kg/m³), ``qp`` and ``qs``, one row per layer. Other
  columns are not kept, nor is the model's ``name`` in CSV.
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
    _with_depth,
    _with_vs,
    check_layered_model,
    require_1d,
)
from seis.io._format import Format
from seis.io._source import PREFIX, Source, open_source, write_bytes, write_text

__all__ = ["read_csv", "read_parquet", "write_csv", "write_parquet"]

#: Columns a table of each kind must have, and its numeric columns.
_REQUIRED = {
    "stations": ("network", "station", "latitude", "longitude", "elevation"),
    "differential_times": tuple(DT_REQUIRED),
    "velocity_model": ("depth", "vp"),  # (and vs, or vp_vs_ratio)
}
_NUMERIC = {
    "stations": ("latitude", "longitude", "elevation", "depth"),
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
    # index_col=False: a row with more fields than the header is an error,
    # never pandas' guess that the first column is an index
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            return pd.read_csv(
                io.StringIO(src.text()), dtype="str", na_filter=False, index_col=False
            )
    except (ValueError, pd.errors.ParserWarning) as e:
        # (pandas' ParserError and EmptyDataError are ValueErrors)
        raise ValueError(f"{src.name}: not a CSV table: {e}") from e


def read_csv(source=None, *, text: str | None = None) -> pd.DataFrame:
    """
    Read a CSV table (see the module docstring), every column as text.

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object, optional
        A path, bytes or a file object, compressed or not.
    text : str, optional
        Literal text to read instead of ``source``.

    Returns
    -------
    DataFrame
        Every column as text (pandas ``str``), exactly as written.

    Raises
    ------
    ValueError
        If it is not a CSV table.
    """
    return _csv(open_source(source, text=text))


def write_csv(table: pd.DataFrame, path) -> None:
    """
    Write a DataFrame as CSV (see the module docstring).

    Numbers are written with every digit (``repr``), so they read back
    exactly.

    Parameters
    ----------
    table : DataFrame
        The table to write, without its index.
    path : str, os.PathLike or file object
        A path, written atomically and compressed by a ``.gz``, ``.bz2``,
        ``.xz`` or ``.zst`` suffix, or a binary file object.

    Raises
    ------
    TypeError
        If ``table`` is not a DataFrame.
    ValueError
        If a field or column name holds a carriage return, which a CSV file
        cannot keep (write Parquet instead).
    """
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"table: must be a DataFrame, got {type(table).__name__}")
    text = table.to_csv(index=False, lineterminator="\n")
    if "\r" in text:
        raise ValueError(
            "a field or column name holds a carriage return, which a CSV file "
            "cannot keep (it reads back as a line end); write Parquet"
        )
    write_text(path, text)


def _parquet(src: Source) -> pd.DataFrame:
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


def read_parquet(source=None) -> pd.DataFrame:
    """
    Read a Parquet table, its columns as stored.

    Parameters
    ----------
    source : str, os.PathLike, bytes or file object, optional
        A path, bytes or a file object.

    Returns
    -------
    DataFrame
        The table, its columns as stored.

    Raises
    ------
    ValueError
        If it is not a Parquet table.
    """
    return _parquet(open_source(source))


def write_parquet(table: pd.DataFrame, path) -> None:
    """
    Write a DataFrame as Parquet, without its index.

    Parameters
    ----------
    table : DataFrame
        The table to write.
    path : str, os.PathLike or file object
        A path, written atomically, or a binary file object.

    Raises
    ------
    TypeError
        If ``table`` is not a DataFrame.
    """
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"table: must be a DataFrame, got {type(table).__name__}")
    buf = io.BytesIO()
    table.to_parquet(buf, index=False)
    write_bytes(path, buf.getvalue())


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


def _to_kind(df: pd.DataFrame, kind: str, name: str, vp_vs_ratio=None):
    """A table read from ``name`` as the shared type of ``kind``; a velocity
    model without ``vs`` needs ``vp_vs_ratio``."""
    if kind == "velocity_model":
        df = _with_depth(df)
    elif vp_vs_ratio is not None:
        raise TypeError("vp_vs_ratio: is for velocity models")
    missing = [c for c in _REQUIRED[kind] if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: a {kind} table needs columns {missing}")
    df = _numbers(df, kind, name)
    try:
        if kind == "stations":
            return channel_table(df)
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
    columns = set(next(csv.reader([line])))
    kinds = _KINDS if kind is None else (kind,)
    return any(set(_REQUIRED[k]) <= columns for k in kinds if k in _REQUIRED)


def _read_csv(src: Source, kind: str, vp_vs_ratio=None):
    return _to_kind(_csv(src), kind, src.name, vp_vs_ratio)


def _write_csv(data, dest, kind: str) -> None:
    write_csv(_from_kind(data, kind), dest)


def _read_parquet(src: Source, kind: str, vp_vs_ratio=None):
    return _to_kind(_parquet(src), kind, src.name, vp_vs_ratio)


def _write_parquet(data, dest, kind: str) -> None:
    write_parquet(_from_kind(data, kind), dest)


_KINDS = ("stations", "differential_times", "velocity_model")

_FORMATS = (
    Format(
        name="csv",
        module="seis.io.table",
        description="CSV table (UTF-8, header line, comma separated)",
        reads=_KINDS,
        writes=_KINDS,
        read=_read_csv,
        write=_write_csv,
        sniff=_sniff_csv,
        extensions=(".csv",),
        read_options=("vp_vs_ratio",),
    ),
    Format(
        name="parquet",
        module="seis.io.table",
        description="Apache Parquet table",
        reads=_KINDS,
        writes=_KINDS,
        read=_read_parquet,
        write=_write_parquet,
        sniff=lambda src, kind: src.prefix().startswith(b"PAR1"),
        extensions=(".parquet", ".pq"),
        read_options=("vp_vs_ratio",),
    ),
)
