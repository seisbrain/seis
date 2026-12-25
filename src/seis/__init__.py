"""
seis: a complete earthquake seismology environment.

Process waveforms, pick and associate phases, locate and relocate
earthquakes, and compute focal mechanisms, source parameters and
magnitudes, on ObsPy objects, pandas tables or numpy arrays. The
namespaces, by task (with the alias the documentation imports them as):

- ``seis.Patch``, ``seis.Spool``, ``seis.spool`` and ``seis.get_coord``:
  waveforms and their processing, as arrays of samples with labelled
  dimensions, of networks and of distributed acoustic sensing (DAS), with
  DASCore's names.
- ``seis.read_inventory`` and ``seis.Inventory``: station metadata.
- ``seis.LayeredModel``, ``seis.GradientModel``, ``seis.SectionModel`` (with
  ``seis.Body``) and ``seis.GridModel``: earth models, which every program takes.
- `seis.waveform` (``wf``): cross-correlation, alignment, rotation, and
  stacks of noise correlations.
- `seis.dvv` (``dvv``): velocity changes (dv/v) from repeating earthquakes and
  noise correlations.
- `seis.inventory` (``inventory``): StationXML and instrument responses.
- `seis.io` (``sio``): one reader and writer per kind of data.
- `seis.taup` (``taup``): travel times, ray parameters and angles of any
  phase in spherical models.
- `seis.pick` (``pick``): pickers, PhaseNet, EQTransformer and SeisBench's
  models among them, triggers and polarities.
- `seis.detect` (``detect``): detection of small earthquakes that look like
  known ones.
- `seis.associate`: phase association with `seis.associate.octo`
  (``octo``) and `seis.associate.real` (``real``).
- `seis.locate`: location and relocation with
  `seis.locate.hypoinverse` (``hypo``), `seis.locate.nonlinloc`
  (``nll``), `seis.locate.growclust` (``grow``) and `seis.locate.hypodd`
  (``hdd``), the differential times they share, and layered velocity
  models from arrival times.
- `seis.source` (``source``): source parameters and magnitudes;
  `seis.source.hash` (``hash``) for focal mechanisms,
  `seis.source.isola` (``isola``) for moment tensors and
  `seis.source.satsi` (``satsi``) for the stress behind groups of
  mechanisms.
- `seis.catalog` (``catalog``): completeness magnitudes and b-values,
  declustering, the ETAS model, and planes of events.
- `seis.surface` (``surface``): dispersion of surface waves in layered
  models and its partial derivatives, curves measured from earthquakes and
  from noise, and S velocities from them.
- `seis.core`: event and station tables, earth models, grids and
  projections shared by every task.
- `seis.greens` (``greens``): Green's-function stores and synthetic
  seismograms, with the engines `seis.greens.wholespace`,
  `seis.greens.qseis` and `seis.greens.hspec96`.
- `seis.simulate` (``simulate``): simulations of waves in the ground, with
  `seis.simulate.specfem2d`.
- `seis.viz` (``viz``): pictures of catalogs, records, dispersion and
  instrument responses, with matplotlib.
- `seis.examples`: example datasets with known truth.
- `seis.citations`: what to cite for the parts of seis that a project uses.
- `seis.warnings` (``sw``) and `seis.exceptions` (``se``): every warning
  and exception class of seis.
- `seis.test`: test helpers, and `seis.test.reference` to run the
  original programs as oracles; `seis.benchmark`: timings against them.
"""

from importlib.metadata import version as _version
from typing import TYPE_CHECKING

from seis import _lazy

if TYPE_CHECKING:  # the lazy names below, for type checkers
    from seis._patch import Coord as Coord
    from seis._patch import Patch as Patch
    from seis._patch import Spool as Spool
    from seis._patch import get_coord as get_coord
    from seis._patch import spool as spool
    from seis.core.earth import Body as Body
    from seis.core.earth import GradientModel as GradientModel
    from seis.core.earth import GridModel as GridModel
    from seis.core.earth import LayeredModel as LayeredModel
    from seis.core.earth import SectionModel as SectionModel
    from seis.inventory import Inventory as Inventory
    from seis.inventory import read_inventory as read_inventory

__version__ = _version("seis")

# The task namespaces and the names below are imported on first access, so
# that ``import seis`` imports neither them nor ObsPy.
__getattr__, __dir__ = _lazy.attributes(
    __name__,
    globals(),
    modules=(
        "associate",
        "catalog",
        "citations",
        "core",
        "detect",
        "dvv",
        "examples",
        "exceptions",
        "greens",
        "inventory",
        "io",
        "locate",
        "pick",
        "simulate",
        "source",
        "surface",
        "taup",
        "test",
        "viz",
        "warnings",
        "waveform",
    ),
    names={
        "Coord": "seis._patch",
        "Patch": "seis._patch",
        "Spool": "seis._patch",
        "get_coord": "seis._patch",
        "spool": "seis._patch",
        "Body": "seis.core.earth",
        "GradientModel": "seis.core.earth",
        "GridModel": "seis.core.earth",
        "LayeredModel": "seis.core.earth",
        "SectionModel": "seis.core.earth",
        "Inventory": "seis.inventory",
        "read_inventory": "seis.inventory",
    },
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("seis",)

__all__ = [
    "Body",
    "Coord",
    "GradientModel",
    "GridModel",
    "Inventory",
    "LayeredModel",
    "Patch",
    "SectionModel",
    "Spool",
    "__version__",
    "get_coord",
    "read_inventory",
    "spool",
]
