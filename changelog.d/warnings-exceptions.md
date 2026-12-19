### Changed

- Every warning of seis is a class of `seis.warnings` (`import seis.warnings as sw`), the same for every program. Program namespaces no longer have warning classes: `hypo.MissingStationWarning`, `hdd.MissingStationWarning` and the others are `sw.MissingStationWarning`. `seis.core.warnings` is gone. The messages are the same.
- The warnings form four groups, each a class to filter by: `SkippedWarning` (input left out), `FailedWarning` (an item without a result), `AdjustedWarning` (a value seis replaced or chose) and `QualityWarning` (a result to doubt, or a risky setting). `TimeOutOfRangeWarning` and `StationPositionWarning` are in two groups, skipped and adjusted. `SeisWarning` is still the base of all of them.
- The base classes of one program are gone: `GreensWarning`, `GrowClustWarning`, `HashWarning`, `HypoddWarning`, `HypoinverseWarning`, `IsolaWarning`, `NonLinLocWarning`, `OctoWarning`, `PickWarning`, `RealWarning`, `SourceWarning`, `TaupWarning`, `WaveformWarning`, and `ModelInputWarning` of the picking models. To filter the warnings of one program, call it inside `warnings.catch_warnings()` and filter `SeisWarning`.
- These classes have a new name, and some of them merge:

  | Was | Is in `seis.warnings` |
  |---|---|
  | GrowClust's `UnusableEventWarning` | `EventSkippedWarning` |
  | GrowClust's `UnknownEventWarning` and `DifferentialTimeWarning`, HypoDD's `DataDroppedWarning` | `DifferentialTimeSkippedWarning` |
  | GrowClust's `TravelTimeWarning` | `OutsideModelWarning` |
  | HypoDD's `NotRelocatedWarning` | `LocationFailedWarning` |
  | `seis.waveform.DvvWarning` | `DvvFailedWarning` |
  | `seis.associate.octo.compat.PyOctoCompatWarning` | `CompatWarning` |
  | `seis.citations.ScanWarning` | `CitationScanWarning` |

- A filter on `PickSkippedWarning` no longer catches NonLinLoc's missing stations (`MissingStationWarning`) or the missing waveforms of `seis.waveform` (`MissingWaveformWarning`). `SkippedWarning` catches all three.
- HypoDD's warning about a type weight of -9 is a `QualityWarning` (was the base class `HypoddWarning`).
- Every exception seis defines is a class of `seis.exceptions` (`import seis.exceptions as se`) and subclasses `SeisError` besides the builtin exception it did, so `except ValueError` works as before. `seis.io.FormatError` is `se.FormatError`, and `ProgramError` and `ProgramNotFoundError` of `seis.test.reference` are there too. `seis.source.isola` raises `se.GreensStoreError` (a `ValueError`) where the Green's functions of a velocity model cannot be computed.
