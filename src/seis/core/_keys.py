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

import os
import sys

import numpy as np
import pandas as pd


def id_string(resource_id) -> str:
    """
    The id string of a str or a resource identifier (ObsPy's, or one from a cell
    of the tables); ``""`` for None; ``str()`` of anything else (e.g. an integer
    event number).
    """
    return "" if resource_id is None else str(resource_id)


def id_strings(values: pd.Series) -> pd.Series:
    """
    A column of ids as text: a str column as ``astype(str)`` gives it, any
    other column through `id_string()` per value.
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


def _of_module(obj, module: str, names: tuple) -> bool:
    # (No object of a module exists before it is imported; while another thread
    # imports it, its classes may not be there yet.)
    sc = sys.modules.get(module)
    return isinstance(obj, tuple(getattr(sc, n) for n in names if hasattr(sc, n)))


def is_obspy(obj, *names: str) -> bool:
    """
    Whether ``obj`` is an object of one of ObsPy's event classes ``names``.
    Does not import ObsPy.
    """
    return _of_module(obj, "obspy.core.event", names)


def is_path(obj) -> bool:
    """Whether ``obj`` is a path: a ``str`` always is one, never content."""
    return isinstance(obj, str | os.PathLike)


def is_inventory(obj, *names: str) -> bool:
    """
    Whether ``obj`` is an ObsPy Inventory, or one of ObsPy's inventory classes
    ``names``. Does not import ObsPy.
    """
    return _of_module(obj, "obspy.core.inventory", names or ("Inventory",))


__all__ = [
    "id_string",
    "id_strings",
    "is_inventory",
    "is_obspy",
    "is_path",
    "isin",
    "keys",
]
