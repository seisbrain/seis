"""Package attributes imported on first access, listed by ``dir()``."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Mapping


def attributes(
    package: str,
    namespace: dict,
    modules: Iterable[str] = (),
    names: Mapping[str, str] | None = None,
) -> tuple[Callable[[str], object], Callable[[], list[str]]]:
    """
    The module ``__getattr__`` and ``__dir__`` of ``package``: its
    subpackages ``modules`` are imported when first accessed, and each of
    ``names`` is the attribute of that name of the module it maps to.
    ``namespace`` is the package's ``globals()``.
    """
    modules = tuple(modules)
    names = dict(names or {})

    def __getattr__(name: str):
        if name in modules:
            return importlib.import_module(f"{package}.{name}")
        if name in names:
            return getattr(importlib.import_module(names[name]), name)
        raise AttributeError(f"module {package!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        return sorted({*namespace, *modules, *names})

    return __getattr__, __dir__
