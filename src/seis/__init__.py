"""
seis: a complete earthquake seismology environment.

Process waveforms, pick and associate phases, locate and relocate
earthquakes, and compute focal mechanisms, source parameters and
magnitudes, on ObsPy objects, pandas tables or numpy arrays. The
namespaces, by task (with the alias the documentation imports them as):

- ``seis.read``, ``seis.Stream``, ``seis.Trace``, ``seis.read_inventory``
  and ``seis.Inventory``: ObsPy's entry points.
- `seis.waveform` (``wf``): processing, cross-correlation, alignment and
  velocity changes (dv/v).
- `seis.inventory` (``ainv``): StationXML and instrument responses.
- `seis.io` (``aio``): one reader and writer per kind of data.
- `seis.pick` (``apick``): pickers, triggers and polarities;
  `seis.pick.seisbench` (``asb``) runs SeisBench's models.
- `seis.associate`: phase association with `seis.associate.octo`
  (``octo``).
- `seis.locate`: location and relocation with
  `seis.locate.hypoinverse` (``hypo``), `seis.locate.nonlinloc`
  (``nll``), `seis.locate.growclust` (``grow``) and `seis.locate.hypodd`
  (``hdd``), and the differential times they share.
- `seis.source` (``asrc``): source parameters and magnitudes;
  `seis.source.hash` (``ahash``) for focal mechanisms.
- `seis.core`: event and station tables, velocity models, grids and
  projections shared by every task.
- `seis.examples`: example datasets with known truth.
- `seis.test`: test helpers, and `seis.test.reference` to run the
  original programs as oracles.
"""

from importlib.metadata import version as _version

__version__ = _version("seis")

_WAVEFORM = ("Stream", "Trace", "read")
_INVENTORY = ("Inventory", "read_inventory")


def __getattr__(name: str):
    # seis.Trace, seis.Stream, seis.read, seis.Inventory and
    # seis.read_inventory, without importing ObsPy when seis is imported.
    if name in _WAVEFORM:
        from seis import waveform

        return getattr(waveform, name)
    if name in _INVENTORY:
        from seis import inventory

        return getattr(inventory, name)
    raise AttributeError(f"module 'seis' has no attribute {name!r}")


__all__ = [
    "Inventory",
    "Stream",
    "Trace",
    "__version__",
    "read",
    "read_inventory",
]
