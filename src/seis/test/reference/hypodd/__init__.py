"""Run a locally built HypoDD (not distributed). See `relocate()`."""

from seis.locate.hypodd.io import read_reloc
from seis.test.reference.hypodd.core import MAX_SVD_EVENTS, relocate

__all__ = ["MAX_SVD_EVENTS", "read_reloc", "relocate"]
