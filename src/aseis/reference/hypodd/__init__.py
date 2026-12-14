"""Run a locally built HypoDD (not distributed). See :func:`relocate`."""

from aseis.hypodd.io import read_reloc
from aseis.reference.hypodd.core import MAX_SVD_EVENTS, relocate

__all__ = ["MAX_SVD_EVENTS", "read_reloc", "relocate"]
