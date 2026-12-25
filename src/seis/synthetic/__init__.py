"""
Synthetic seismograms: from stores of Green's functions, or by simulating the
waves in a section of the ground.

A `Store` holds displacement for a step source in blocks of basis
traces (``ZSS RSS TSS ZDS RDS TDS ZDD RDD ZEX REX`` for moment tensors,
``ZVF RVF ZHF RHF THF`` for forces) on a grid of source depth, receiver
depth and distance, with a block index and a manifest. An engine computes
one: `seis.synthetic.wholespace` the exact whole space, `seis.synthetic.qseis`
(the reflectivity method) and `seis.synthetic.hspec96` (wavenumber
integration) layered media; `compute_for_pairs()` chooses the grid of the
last for given sources and receivers. `seis.io.write_greens()` and
`seis.io.read_greens()` keep it as a zarr store. `seismograms()` turns a
store into synthetic seismograms for sources (`source()`, or the events of
a catalog) at stations, and `basis_seismograms()` gives the design matrix
of a moment-tensor inversion.

`seis.synthetic.specfem2d` (``sf2``) needs no store: it steps the motion of the
ground in a vertical section forward in time, by spectral elements.

The conventions: SI units (m, s, N·m, N), Z up, R
away from the source, T 90° clockwise from R seen from above (ObsPy's
``NE->RT``), depths positive down.
"""

from seis import _lazy
from seis.synthetic._pairs import compute_for_pairs
from seis.synthetic._source import Source, source
from seis.synthetic._store import FORCE_COMPONENTS, MOMENT_COMPONENTS, Store, concat
from seis.synthetic._synth import SETTINGS, basis_seismograms, seismograms

__getattr__, __dir__ = _lazy.attributes(
    __name__, globals(), modules=("hspec96", "qseis", "specfem2d", "wholespace")
)

# The moment-tensor and force representation (Aki & Richards) and the
# basis of ten moment-tensor Green's functions combined by azimuth.
__cite__ = ("aki2002", "minson2008")

__all__ = [
    "FORCE_COMPONENTS",
    "MOMENT_COMPONENTS",
    "SETTINGS",
    "Source",
    "Store",
    "basis_seismograms",
    "compute_for_pairs",
    "concat",
    "seismograms",
    "source",
]
