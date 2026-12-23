"""
Green's functions: stores of basis traces, and synthetic seismograms
from them.

A `Store` holds displacement for a step source in blocks of basis
traces (``ZSS RSS TSS ZDS RDS TDS ZDD RDD ZEX REX`` for moment tensors,
``ZVF RVF ZHF RHF THF`` for forces) on a grid of source depth, receiver
depth and distance, with a block index and a manifest. An engine computes
one: `seis.greens.wholespace` the exact whole space, `seis.greens.qseis`
(the reflectivity method) and `seis.greens.hspec96` (wavenumber
integration) layered media; `compute_for_pairs()` chooses the grid of the
last for given sources and receivers. `seis.io.write_greens()` and
`seis.io.read_greens()` keep it as a zarr store. `seismograms()` turns a
store into synthetic seismograms for sources (`source()`, or the events of
a catalog) at stations, and `basis_seismograms()` gives the design matrix
of a moment-tensor inversion.

The conventions (``seis-greens-1``): SI units (m, s, N·m, N), Z up, R
away from the source, T 90° clockwise from R seen from above (ObsPy's
``NE->RT``), depths positive down, 3D axes x east, y north, z up.
"""

from seis import _lazy
from seis.greens._engine import rate_groups
from seis.greens._pairs import compute_for_pairs
from seis.greens._source import Source, source
from seis.greens._store import (
    CONVENTIONS,
    DIMS_3D,
    FORCE_COMPONENTS,
    LAYERED_DIMS,
    MODEL_COLUMNS,
    MOMENT_COMPONENTS,
    Store,
    check,
    concat,
    layered_block,
)
from seis.greens._synth import (
    DEFAULTS,
    basis_seismograms,
    basis_seismograms_arrays,
    seismograms,
    seismograms_arrays,
)

__getattr__, __dir__ = _lazy.attributes(
    __name__, globals(), modules=("hspec96", "qseis", "wholespace")
)

# The moment-tensor and force representation (Aki & Richards) and the
# basis of ten moment-tensor Green's functions combined by azimuth.
__cite__ = ("aki2002", "minson2008")

__all__ = [
    "CONVENTIONS",
    "DEFAULTS",
    "DIMS_3D",
    "FORCE_COMPONENTS",
    "LAYERED_DIMS",
    "MODEL_COLUMNS",
    "MOMENT_COMPONENTS",
    "Source",
    "Store",
    "basis_seismograms",
    "basis_seismograms_arrays",
    "check",
    "compute_for_pairs",
    "concat",
    "layered_block",
    "rate_groups",
    "seismograms",
    "seismograms_arrays",
    "source",
]
