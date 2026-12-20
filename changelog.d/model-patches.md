### Added

- `seis.pick.model_pick`, `model_detection`, `model_characteristic`, `seis.pick.seisbench.pick` and `seis.pick.seisbench.characteristic` take a `seis.Patch`, a `seis.Spool` or anything `seis.spool()` reads, such as the path of a miniSEED file, as well as ObsPy streams, with the same picks and probabilities for the same records. The picks of a file can differ where ObsPy rounds its sampling rate (SAC files, and miniSEED at rates such as 142.857 Hz). For a patch, a spool or a file, `model_characteristic` and `seis.pick.seisbench.characteristic` give a `seis.Spool`: a patch for each instrument and interval, whose channels are the outputs of the model (`seed_channel` `PhaseNet_P`, ...).

### Changed

- The model pickers and `seis.pick.seisbench` warn with a `ChannelSkippedWarning` of channels without a channel code, which they left out without a word, and refuse a patch in which several channels have the same codes.
- The model pickers do not read `stats.calib`: overlapping traces that differ in it alone are merged by their samples. SeisBench stops at such a stream.
- `seis.pick.seisbench.pick` and `characteristic` split traces at gaps (masked samples), as `model_pick` does. SeisBench read the samples under the mask.
