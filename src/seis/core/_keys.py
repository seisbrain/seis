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
    The id string of a str, an ObsPy or a pydantic resource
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
    other column through `id_string()` per value (``astype(str)`` of
    a pydantic id is its repr, ``"id='smi:...'"``).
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


#: The modules whose pydantic event classes seis reads: its own and
#: obsplus's, the same classes by name.
PYDANTIC_SCHEMAS = ("seis.core._pydantic", "obsplus.events.schema")


def pydantic_schema(like=None):
    """
    The module of pydantic event classes: that of ``like`` when it is a
    pydantic Catalog or Event (obsplus's for an obsplus object), else seis's,
    imported on first use.
    """
    for name in PYDANTIC_SCHEMAS:
        if _of_schema(like, name, ("Catalog", "Event")):
            return sys.modules[name]
    import seis.core._pydantic as sc

    return sc


def _of_schema(obj, module: str, names: tuple) -> bool:
    # (No object of a module exists before it is imported; while another thread
    # imports it, its classes may not be there yet.)
    sc = sys.modules.get(module)
    return isinstance(obj, tuple(getattr(sc, n) for n in names if hasattr(sc, n)))


def is_pydantic(obj, *names: str) -> bool:
    """
    Whether ``obj`` is a pydantic object, seis's or obsplus's, of one of the
    classes ``names``. Imports neither.
    """
    return any(_of_schema(obj, name, names) for name in PYDANTIC_SCHEMAS)


def is_obspy(obj, *names: str) -> bool:
    """
    Whether ``obj`` is an object of one of ObsPy's event classes ``names``.
    Does not import ObsPy.
    """
    return _of_schema(obj, "obspy.core.event", names)


def is_path(obj) -> bool:
    """Whether ``obj`` is a path: a ``str`` always is one, never content."""
    return isinstance(obj, str | os.PathLike)


def is_event(obj) -> bool:
    """Whether ``obj`` is one event (not a catalog), ObsPy's or pydantic."""
    return is_obspy(obj, "Event") or is_pydantic(obj, "Event")


def is_inventory(obj, *names: str) -> bool:
    """
    Whether ``obj`` is an ObsPy Inventory, or one of ObsPy's inventory classes
    ``names``. Does not import ObsPy.
    """
    return _of_schema(obj, "obspy.core.inventory", names or ("Inventory",))


__all__ = [
    "id_string",
    "id_strings",
    "is_event",
    "is_inventory",
    "is_obspy",
    "is_path",
    "is_pydantic",
    "isin",
    "keys",
    "pydantic_schema",
]
