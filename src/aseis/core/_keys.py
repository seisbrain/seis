"""
Keys of the core: resource id strings, row keys and membership tests,
one way each.

Row keys are the values of several columns joined by NUL (which XML, and
so QuakeML ids and codes, cannot contain) into one string. Strings, unlike
tuples or MultiIndex entries, are not tracked by the garbage collector,
whose passes over large catalogs made tuple keys slow; and a set lookup is
many times faster than ``Series.isin`` with Python values on Arrow strings.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def id_string(resource_id) -> str:
    """
    The id string of a str, an ObsPy or an obsplus pydantic resource
    identifier (whose ``str()`` is a repr, never the id); ``""`` for None;
    ``str()`` of anything else (e.g. an integer event number).
    """
    if resource_id is None:
        return ""
    if isinstance(resource_id, str):
        return resource_id
    return str(getattr(resource_id, "id", resource_id))


def id_strings(values: pd.Series) -> pd.Series:
    """
    A column of ids as text: a str column as ``astype(str)`` gives it, any
    other column through :func:`id_string` per value (``astype(str)`` of
    an obsplus pydantic id is its repr, ``"id='smi:...'"``).
    """
    if isinstance(values.dtype, pd.StringDtype) or (
        pd.api.types.infer_dtype(values, skipna=False) == "string"
    ):
        return values.astype("str")  # (no Python call per value)
    return values.map(id_string).astype("str")


def keys(df: pd.DataFrame, *columns: str) -> np.ndarray:
    """The key of each row of ``df`` over ``columns`` (an object array)."""
    out = df[columns[0]].astype("str")
    for c in columns[1:]:
        out = out + "\x00" + df[c].astype("str")
    return out.to_numpy(dtype=object)


def isin(values, allowed) -> np.ndarray:
    """
    Whether each of ``values`` (a Series, array or list of keys) is in
    ``allowed`` (a set lookup).
    """
    if isinstance(values, pd.Series | pd.Index):
        values = values.to_numpy(dtype=object)
    allowed = allowed if isinstance(allowed, set | frozenset) else set(allowed)
    return np.fromiter((v in allowed for v in values), bool, len(values))


def obsplus_schema():
    """The obsplus pydantic schema module, imported on first use."""
    import obsplus.events.schema as sc

    return sc


def is_pydantic(obj, *names: str) -> bool:
    """
    Whether ``obj`` is an obsplus pydantic object of one of the classes
    ``names``. No obsplus object exists before obsplus is imported, so this
    never imports it.
    """
    sc = sys.modules.get("obsplus.events.schema")
    return sc is not None and isinstance(obj, tuple(getattr(sc, n) for n in names))


__all__ = [
    "id_string",
    "id_strings",
    "is_pydantic",
    "isin",
    "keys",
    "obsplus_schema",
]
