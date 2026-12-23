### Changed

- `seis.warnings` has 19 classes instead of 54: the class says what a warning is about, its message why. To silence one reason, give `warnings.filterwarnings("ignore", message=...)` the start of its message. The classes that went, and what to filter instead:

  | Now | Before |
  |---|---|
  | `MissingWaveformWarning` | `ChannelSkippedWarning`, `MissingWindowWarning`, `ModelDataSkippedWarning`, `SpectrumSkippedWarning`, `StationSkippedWarning` |
  | `FileSkippedWarning` | `CitationScanWarning`, `PatchSkippedWarning` |
  | `DataSkippedWarning` (new) | `DifferentialTimeSkippedWarning`, `DuplicateWarning`, `MissingModeWarning`, `MissingRayWarning`, `PeriodSkippedWarning`, `PhaseSkippedWarning`, `RatioSkippedWarning` |
  | `FitFailedWarning` | `DvvFailedWarning`, `EnergyFailedWarning`, `GridFailedWarning`, `MagnitudeFailedWarning`, `MechanismFailedWarning` |
  | `AdjustedWarning` | `DepthClampedWarning`, `MissingElevationWarning`, `ModelPreprocessingWarning`, `StationPositionWarning`, `TimeOutOfRangeWarning` |
  | `SearchEdgeWarning` | `OutsideModelWarning` |
  | `PoorFitWarning` | `CurveWarning`, `IllConditionedWarning`, `LocalMinimumWarning`, `PolarityCoverageWarning`, `UnlinkedGroupsWarning` |
  | `RiskySettingWarning` (new) | `CoarseStoreWarning`, `CycleSkippingWarning`, `ExtrapolationWarning`, `ModelComponentsWarning`, `ShortSourceWarning`, `ShortWindowWarning`, `WavenumberCapWarning` |
  | `QualityWarning` | `CompatWarning` |
