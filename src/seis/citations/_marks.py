"""Citation marks on seis's functions, classes and modules, and reading them.

A mark is the attribute ``__cite__``, a tuple of bibliography keys: set on
a function or class by `cite`, written as a module global for a module.
Using a marked symbol, or anything inside a marked module, cites its keys.
"""

from __future__ import annotations

import functools
import importlib
import inspect
import sys

from seis.citations._bib import OBSPY

#: Citations of packages other than seis, by top-level module name.
EXTERNAL = {"obspy": OBSPY}

#: The program packages of the binding modules whose classes they export
#: (``hypo.CrustModel`` is defined in ``seis._seis.hypoinverse``).
BINDINGS = {
    "seis._seis.octo": "seis.associate.octo",
    "seis._seis.real": "seis.associate.real",
    "seis._seis.growclust": "seis.locate.growclust",
    "seis._seis.hypodd": "seis.locate.hypodd",
    "seis._seis.hypoinverse": "seis.locate.hypoinverse",
    "seis._seis.nonlinloc": "seis.locate.nonlinloc",
    "seis._seis.hash": "seis.source.hash",
}


def cite(*keys: str):
    """
    Mark a function or class with the references a user of it should cite.

    The decorator returns the object itself with the attribute
    ``__cite__`` set to ``keys``: nothing runs at call time, and the
    signature, docstring and pickling stay as they are. Mark a whole
    module with a module global ``__cite__ = ("key", ...)`` instead.

    Parameters
    ----------
    *keys : str
        Keys of seis's bibliography (`seis.citations.references.bib`).

    Returns
    -------
    callable
        The decorator.

    Examples
    --------
    ```python
    from seis.citations import cite


    @cite("hardebeck2002", "hardebeck2003")
    def focal_mechanisms(catalog): ...
    ```
    """
    if not keys or not all(isinstance(k, str) and k for k in keys):
        raise TypeError("cite: give one or more bibliography keys as strings")

    def mark(obj):
        obj.__cite__ = tuple(
            dict.fromkeys(getattr(obj, "__dict__", {}).get("__cite__", ()) + keys)
        )
        return obj

    return mark


def marks(obj) -> tuple[str, ...]:
    """The keys marked on ``obj`` itself (a class's are not inherited)."""
    if isinstance(obj, property):
        obj = obj.fget
    obj = getattr(obj, "__func__", obj)
    own = getattr(obj, "__dict__", None)
    if own is None:
        return ()
    return tuple(own.get("__cite__", ()))


def _child(obj, part: str):
    """The attribute ``part`` of ``obj``, importing a submodule if needed;
    None when there is none."""
    try:
        return getattr(obj, part)
    except AttributeError:
        pass
    if inspect.ismodule(obj) and part != "__main__":  # it would run the CLI
        try:
            return importlib.import_module(f"{obj.__name__}.{part}")
        except ImportError:
            return None
    return None


def walk(name: str) -> list:
    """The objects along the dotted seis name ``name``, from the ``seis``
    package to the last attribute seis has (the walk stops at the first it
    lacks)."""
    obj = importlib.import_module("seis")
    out = [obj]
    for part in name.split(".")[1:]:
        obj = _child(obj, part)
        if obj is None:
            break
        out.append(obj)
    return out


@functools.cache
def keys_of(name: str) -> tuple[str, ...]:
    """
    The citations of the dotted name ``name`` (``"seis.locate.nonlinloc"``,
    ``"seis.spool"``): the marks of each module and object along it and, when
    seis has the whole name, of the modules that define its object. Names
    outside seis give the citations of `EXTERNAL`.
    """
    root = name.split(".")[0]
    if root != "seis":
        return EXTERNAL.get(root, ())
    objs = walk(name)
    keys = [key for obj in objs for key in marks(obj)]
    if len(objs) == name.count(".") + 1:
        keys += _defining_modules(objs[-1])
    return tuple(dict.fromkeys(keys))


def _defining_modules(obj) -> list[str]:
    """The marks of the seis modules (and their packages) defining ``obj``."""
    module = getattr(getattr(obj, "__func__", obj), "__module__", None)
    if inspect.ismodule(obj) or not isinstance(module, str):
        return []
    keys: list[str] = []
    if module in BINDINGS:
        module = BINDINGS[module]
        importlib.import_module(module)
    parts = module.split(".")
    if parts[0] != "seis":
        return list(EXTERNAL.get(parts[0], ()))
    for i in range(1, len(parts) + 1):
        keys += marks(sys.modules.get(".".join(parts[:i])))
    return keys


def name_of(obj) -> str:
    """The dotted name of a module, function, class or method."""
    if inspect.ismodule(obj):
        return obj.__name__
    if isinstance(obj, property):
        obj = obj.fget
    obj = getattr(obj, "__func__", obj)
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None)
    if not (isinstance(module, str) and isinstance(qualname, str)):
        raise TypeError(f"cannot name {obj!r}: give a function, class, module or name")
    return f"{module}.{qualname}"
