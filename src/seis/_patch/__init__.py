"""
Patches and spools: `seis.Patch`, `seis.Spool` and their coordinates.

Thin classes over ``seis._seis.patch``, the bindings of the Rust crate
dasrust, with the names and the semantics of DASCore.
"""

from seis._patch._coords import Coord, get_coord
from seis._patch._patch import Patch
from seis._patch._spool import Spool, spool

__all__ = ["Coord", "Patch", "Spool", "get_coord", "spool"]
