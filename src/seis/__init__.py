"""
seis: a complete earthquake seismology environment.

Process waveforms, pick and associate phases, locate and relocate
earthquakes, and compute focal mechanisms, source parameters and
magnitudes, on ObsPy objects, pandas tables or numpy arrays. The
namespaces, by task (with the alias the documentation imports them as):

- ``seis.read``, ``seis.Stream``, ``seis.Trace``, ``seis.read_inventory``
  and ``seis.Inventory``: ObsPy's entry points.
- ``seis.Patch``, ``seis.Spool``, ``seis.spool`` and ``seis.get_coord``:
  arrays of samples with labelled dimensions, of networks and of
  distributed acoustic sensing (DAS), with DASCore's names.
- `seis.waveform` (``wf``): processing, cross-correlation, alignment and
  velocity changes (dv/v).
- `seis.inventory` (``inventory``): StationXML and instrument responses.
- `seis.io` (``sio``): one reader and writer per kind of data.
- `seis.pick` (``pick``): pickers, triggers and polarities;
  `seis.pick.seisbench` (``seisbench``) runs SeisBench's models.
- `seis.associate`: phase association with `seis.associate.octo`
  (``octo``).
- `seis.locate`: location and relocation with
  `seis.locate.hypoinverse` (``hypo``), `seis.locate.nonlinloc`
  (``nll``), `seis.locate.growclust` (``grow``) and `seis.locate.hypodd`
  (``hdd``), and the differential times they share.
- `seis.source` (``source``): source parameters and magnitudes;
  `seis.source.hash` (``hash``) for focal mechanisms.
- `seis.core`: event and station tables, velocity models, grids and
  projections shared by every task.
- `seis.greens` (``greens``): Green's-function stores and synthetic
  seismograms, with the engines `seis.greens.wholespace` and
  `seis.greens.qseis`.
- `seis.examples`: example datasets with known truth.
- `seis.warnings` (``sw``) and `seis.exceptions` (``se``): every warning
  and exception class of seis.
- `seis.test`: test helpers, and `seis.test.reference` to run the
  original programs as oracles.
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
    from seis.inventory import Inventory as Inventory
    from seis.inventory import read_inventory as read_inventory
    from seis.waveform import Stream as Stream
    from seis.waveform import Trace as Trace
    from seis.waveform import read as read

__version__ = _version("seis")

# The task namespaces, and ObsPy's entry points (seis.read, ...), are
# imported on first access, so that ``import seis`` imports neither them
# nor ObsPy.
__getattr__, __dir__ = _lazy.attributes(
    __name__,
    globals(),
    modules=(
        "associate",
        "citations",
        "core",
        "examples",
        "exceptions",
        "greens",
        "inventory",
        "io",
        "locate",
        "pick",
        "source",
        "taup",
        "test",
        "warnings",
        "waveform",
    ),
    names={
        "Coord": "seis._patch",
        "Patch": "seis._patch",
        "Spool": "seis._patch",
        "get_coord": "seis._patch",
        "spool": "seis._patch",
        "Stream": "seis.waveform",
        "Trace": "seis.waveform",
        "read": "seis.waveform",
        "Inventory": "seis.inventory",
        "read_inventory": "seis.inventory",
    },
)

#: What to cite for anything used from this package (`seis.citations`).
__cite__ = ("seis",)

__all__ = [
    "Coord",
    "Inventory",
    "Patch",
    "Spool",
    "Stream",
    "Trace",
    "__version__",
    "get_coord",
    "read",
    "read_inventory",
    "spool",
]
