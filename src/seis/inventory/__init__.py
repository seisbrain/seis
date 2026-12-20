"""Inventories and instrument responses in Rust.

`read_inventory()` reads FDSN StationXML into an `Inventory`: tables of
stations and channels, the response of each channel
(`Inventory.get_response()`), and the file as it was for
`Inventory.write()`. `seis.Patch.remove_response()` and
`seis.Spool.remove_response()` take one to remove responses from waveforms.
"""

from __future__ import annotations

from seis.inventory._inventory import Inventory, Response, read_inventory

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("beyreuther2010", "megies2011", "krischer2015")

__all__ = ["Inventory", "Response", "read_inventory"]
