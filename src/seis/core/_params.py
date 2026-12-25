"""
One source of parameter defaults: the Rust crate, whose binding exports them
as ``DEFAULTS``.

A public function names its options with their defaults in its signature, and
takes the original program's other parameters in ``settings``, a dict of
names of the package's ``SETTINGS``::

    from seis._seis import growclust as _growclust
    from seis.core._params import Defaults, check_settings, takes_settings

    SETTINGS = Defaults(
        {k: v for k, v in _growclust.DEFAULTS.items() if k not in _OPTIONS}
    )

    @takes_settings(SETTINGS)
    def relocate(catalog, *, min_good_cc=0.6, settings=None):
        settings = check_settings(settings, SETTINGS)
        _growclust.relocate(..., min_good_cc=min_good_cc, **settings)

``tests/core/test_api.py`` compares both with the Rust defaults, and the lines of
the docstring on ``settings`` with ``SETTINGS``.

`Defaults` is a ``dict`` that refuses changes: ``SETTINGS.copy()``,
``dict(SETTINGS)``, ``{**SETTINGS}`` and ``SETTINGS | {...}`` give plain
dicts to edit, and ``json.dumps(SETTINGS)`` works.
"""

from __future__ import annotations

import functools
import inspect
import re
from collections.abc import Callable, Container, Iterable, Mapping
from typing import Any


def _frozen(value: Any) -> Any:
    """``value`` read-only: lists and tuples as tuples, mappings as
    `Defaults`, at every depth."""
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
    A read-only dict of parameter names to their (Rust) defaults. Arrays
    within are read-only views, lists are frozen to tuples and dicts to
    ``Defaults``; every change raises ``TypeError``. ``copy()`` and ``|``
    return plain dicts. ``whole``: those that they are a `part()` of.
    """

    whole: Defaults

    def __init__(self, values: Mapping[str, Any]):
        super().__init__((k, _frozen(v)) for k, v in dict(values).items())
        self.whole = self

    def part(self, names: Iterable[str]) -> Defaults:
        """Those of ``names``: the settings of one function of several."""
        out = Defaults({name: self[name] for name in names})
        out.whole = self.whole
        return out

    __setitem__ = __delitem__ = __ior__ = _read_only
    clear = pop = popitem = setdefault = update = _read_only

    def copy(self) -> dict[str, Any]:
        """A plain (editable) dict of the defaults."""
        return dict(self)

    def __reduce__(self):
        return (type(self), (dict(self),))

    def __repr__(self) -> str:
        return f"Defaults({dict.__repr__(self)})"


def _plain(value: Any) -> Any:
    """``value`` with arrays and lists as tuples, to compare."""
    value = value.tolist() if hasattr(value, "tolist") else value
    return tuple(map(_plain, value)) if isinstance(value, list | tuple) else value


def check_settings(
    settings: Mapping[str, Any] | None,
    known: Mapping[str, Any],
    unused: Iterable[str] = (),
    given: str = "",
) -> dict[str, Any]:
    """
    The ``settings`` that were given to a function (None: none), without those
    that are None. ``known`` has the ones that it takes, with their defaults.
    Another name is a ``ValueError`` that lists them, and so is one of ``unused``,
    those that have no effect in a run with ``given`` (e.g. ``"grids"``).

    A setting at its default is never an error: one of ``unused``, or of another
    function of the package (``known.whole``), is then left out.
    """
    whole = known.whole if isinstance(known, Defaults) else known
    out = {}
    for name, value in dict(settings or {}).items():
        used = name in known and name not in unused
        if value is not None and used:
            out[name] = value
        elif not used and (
            name not in whole
            or (value is not None and _plain(value) != _plain(whole[name]))
        ):
            if name in known:
                raise ValueError(f"settings: {name!r} has no effect with {given}")
            raise ValueError(f"settings: no {name!r}; there are {', '.join(known)}")
    return out


def check_given(options: Mapping[str, Any]) -> None:
    """Error for an option that is None, of the ``options`` that have another
    default: None is not the default, as it is in ``settings``."""
    for name, value in options.items():
        if value is None:
            raise ValueError(f"{name}: must be given, got None")


def refuse_unused(
    function: Callable, given: Mapping[str, Any], names: Iterable[str], beside: str
) -> None:
    """``ValueError`` for the first of ``names``, options of ``function`` that
    have no effect ``beside`` another (e.g. ``"grids"``), that is ``given``
    another value than its default."""
    options = inspect.signature(function).parameters
    for name in names:
        if given[name] != options[name].default:
            raise ValueError(f"{name}: has no effect with {beside}")


#: Names of the binding that are words too.
_WORDS = {"end", "off", "on", "start"}


def _said(names: Iterable[str]) -> re.Pattern[str]:
    """Where an error of the binding says one of its ``names``: words that are
    other words too only as the parameter it is about, in quotes or with a value."""
    words = "|".join(_WORDS.intersection(names)) or "(?!)"
    others = "|".join({*names} - _WORDS) or "(?!)"
    return re.compile(
        rf"(?<!\w)(?:{others})(?!\w)"
        rf"|(?:^|(?<=invalid parameter ))(?:{words})(?=[:\[])"
        rf"|(?<=')(?:{words})(?=')|\b(?:{words})(?= \(-?\d)"
    )


def compiled_names[**P, R](
    **names: str | tuple[str, str],
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    The decorator of a public function some of whose options have other names in
    the binding: ``names`` are those, each with the option's
    (``freqmin="frequency_min"``), or those of the two ends of a pair. An error of
    the binding then says the option's name. The function keeps them as
    ``compiled_names``, by which ``tests/core/test_api.py`` finds the defaults.
    """
    said = _said(names)
    ours = {k: v if isinstance(v, str) else " and ".join(v) for k, v in names.items()}

    def wrap(function: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(function)
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return function(*args, **kwargs)
            except (TypeError, ValueError) as error:
                # (Python's own error of a keyword that isn't there says that one)
                wrong = kwargs.keys() & names.keys()
                if error.args and isinstance(error.args[0], str) and not wrong:
                    text = said.sub(lambda name: ours[name[0]], error.args[0])
                    error.args = (text, *error.args[1:])
                raise

        call.__dict__["compiled_names"] = names
        return call

    return wrap


def takes_settings[**P, R](
    known: Container[str],
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    The decorator of a public function with ``settings`` (``known``: those that
    it takes): the ``TypeError`` of one given as a keyword says where it goes.
    """

    def wrap(function: Callable[P, R]) -> Callable[P, R]:
        title = getattr(function, "__qualname__", "")

        @functools.wraps(function)
        def call(*args: P.args, **kwargs: P.kwargs) -> R:
            for name in kwargs:
                if name in known:
                    raise TypeError(
                        f"{name} is no option of {title}(): it goes in settings, "
                        f"settings={{{name!r}: ...}}"
                    )
            return function(*args, **kwargs)

        return call

    return wrap


__all__ = [
    "Defaults",
    "check_given",
    "check_settings",
    "compiled_names",
    "refuse_unused",
    "takes_settings",
]
