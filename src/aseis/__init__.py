"""
aseis: established seismology programs rewritten in Rust, used from Python.

HASH, Hypoinverse, NonLinLoc, GrowClust and HypoDD are reimplemented in Rust
(``crates/aseis-<program>``), compiled into the extension module
``aseis._aseis`` with zero-copy numpy (and Arrow) inputs, and wrapped by the
subpackages ``aseis.hash``, ``aseis.hypoinverse``, ``aseis.nonlinloc``,
``aseis.growclust`` and ``aseis.hypodd``. Each takes an ObsPy or obsplus
pydantic catalog, or event tables (`aseis.core.tables`), and returns
the same kind; `aseis.core.to_obspy()`, `aseis.core.to_pydantic()`
and `aseis.core.to_tables()` convert between them. Use
``catalog.events`` for the length, indexing and iteration of an obsplus
pydantic catalog.

`aseis.core` holds what the programs share: event tables and their
conversions, station tables, velocity models (`aseis.core.velocity`:
xarray Datasets, 1D and 3D), times, warnings and parameter defaults.
`aseis.testing` makes synthetic datasets with known truth. The
original programs are not shipped; `aseis.reference` runs them,
when built locally, as oracles for testing the rewrites.

`aseis.waveform` runs ObsPy's trace processing in Rust; its
`~~aseis.waveform.Trace`, `~~aseis.waveform.Stream` and
`~~aseis.waveform.read()` are also ``aseis.Trace``, ``aseis.Stream`` and
``aseis.read``; `aseis.inventory`'s `~~aseis.inventory.Inventory`
and `~~aseis.inventory.read_inventory()` are ``aseis.Inventory`` and
``aseis.read_inventory`` (imported on first use).
"""

from importlib.metadata import version as _version

__version__ = _version("aseis")

from aseis.core.programs import (
    ProgramError,
    ProgramNotFoundError,
    available_programs,
    program_path,
)

_WAVEFORM = ("Stream", "Trace", "read")
_INVENTORY = ("Inventory", "read_inventory")


def __getattr__(name: str):
    # aseis.Trace, aseis.Stream, aseis.read, aseis.Inventory and
    # aseis.read_inventory, without importing ObsPy when aseis is imported.
    if name in _WAVEFORM:
        from aseis import waveform

        return getattr(waveform, name)
    if name in _INVENTORY:
        from aseis import inventory

        return getattr(inventory, name)
    raise AttributeError(f"module 'aseis' has no attribute {name!r}")


__all__ = [
    "Inventory",
    "ProgramError",
    "ProgramNotFoundError",
    "Stream",
    "Trace",
    "__version__",
    "available_programs",
    "program_path",
    "read",
    "read_inventory",
]
