"""Inventories and instrument responses in Rust.

`read_inventory()` reads FDSN StationXML with a Rust reader into a
lazy `Inventory` (an ``obspy.Inventory`` whose ObsPy objects are
built when first used; see `seis.inventory._inventory`).

`response_spectrum()` evaluates responses as ObsPy's
``Response.get_evalresp_response_for_frequencies`` (evalresp) does, many
at once, each distinct stage once. `seis.Patch.remove_response()` and
`seis.Spool.remove_response()` use the same code to remove responses
from waveforms. Where seis deliberately differs from ObsPy (analog
coefficient stages, response-list phase wrapping, non-motion input
units), ``legacy_obspy=True`` runs ObsPy's code instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from seis import _lazy

if TYPE_CHECKING:  # the lazy names below, for type checkers
    from seis.inventory._inventory import Inventory, read_inventory
    from seis.inventory._response import evalresp_frequencies, response_spectrum

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("beyreuther2010", "megies2011", "krischer2015")

__all__ = [
    "Inventory",
    "evalresp_frequencies",
    "read_inventory",
    "response_spectrum",
]

# (Imported on first access: ``Inventory`` is a class of ObsPy's.)
__getattr__, __dir__ = _lazy.attributes(
    __name__,
    globals(),
    names={
        "Inventory": "seis.inventory._inventory",
        "evalresp_frequencies": "seis.inventory._response",
        "read_inventory": "seis.inventory._inventory",
        "response_spectrum": "seis.inventory._response",
    },
)
