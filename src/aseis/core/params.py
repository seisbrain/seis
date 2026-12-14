"""
One source of parameter defaults.

Public functions take flat keyword arguments that default to ``None``; the
binding fills the Rust default for ``None``, so each default lives in the
Rust crate only. The binding exports them as ``DEFAULTS`` and the Python
module re-exports them read-only::

    from aseis._aseis import hash as _hash
    from aseis.core.params import Defaults

    DEFAULTS = Defaults(_hash.DEFAULTS)

    def focal_mechanisms(catalog, *, n_trials=None, seed=None, max_depth=None):
        _hash.focal_mechanisms(..., **DEFAULTS.given(n_trials=n_trials, seed=seed))
        depth = DEFAULTS.value("max_depth", max_depth)  # where Python needs it

:class:`Defaults` is a ``dict`` that refuses changes: ``DEFAULTS.copy()``,
``dict(DEFAULTS)``, ``{**DEFAULTS}`` and ``DEFAULTS | {...}`` give plain
dicts to edit, and ``json.dumps(DEFAULTS)`` works.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _frozen(value: Any) -> Any:
    """``value`` read-only: lists and tuples as tuples, mappings as
    :class:`Defaults`, at every depth."""
    if isinstance(value, list | tuple):
        return tuple(_frozen(v) for v in value)
    if isinstance(value, Mapping):
        return Defaults(value)
    return value


def _read_only(self, *args, **kwargs):
    raise TypeError(
        f"{type(self).__name__} is read-only; edit a copy (dict(defaults) or "
        "defaults.copy())"
    )


class Defaults(dict):
    """
    A read-only dict of parameter names to their (Rust) defaults. Lists
    within are frozen to tuples (and dicts to ``Defaults``); every change
    raises ``TypeError``. ``copy()`` and ``|`` return plain dicts.
    """

    def __init__(self, values: Mapping[str, Any]):
        super().__init__((k, _frozen(v)) for k, v in dict(values).items())

    __setitem__ = __delitem__ = __ior__ = _read_only
    clear = pop = popitem = setdefault = update = _read_only

    def copy(self) -> dict[str, Any]:
        """A plain (editable) dict of the defaults."""
        return dict(self)

    def __reduce__(self):
        return (type(self), (dict(self),))

    def __repr__(self) -> str:
        return f"Defaults({dict.__repr__(self)})"

    def _check(self, names) -> None:
        unknown = sorted(set(names) - set(self))
        if unknown:
            raise TypeError(f"unknown parameter(s) {unknown}; known: {sorted(self)}")

    def value(self, name: str, value: Any) -> Any:
        """``value``, or the default of ``name`` when ``value`` is None."""
        self._check([name])
        return self[name] if value is None else value

    def given(self, **kwargs: Any) -> dict[str, Any]:
        """
        The keyword arguments that are not None, to pass on to a binding
        that fills the defaults itself. Unknown names raise ``TypeError``.
        """
        self._check(kwargs)
        return {k: v for k, v in kwargs.items() if v is not None}


__all__ = ["Defaults"]
