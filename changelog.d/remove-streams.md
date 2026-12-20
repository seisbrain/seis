### Added

- `seis.Patch.update(data=x)`: a patch of other samples with the same coordinates and attrs.
- `remove_sensitivity` of `seis.Patch` and `seis.Spool` divides each channel by the sensitivity of its instrument. Ground motion comes out in SI units, also where the sensitivity is for nm/s, and the patch says which motion it is.

### Changed

- Functions of waveforms give a spool for ObsPy's streams and traces, as for a file: `seis.pick.characteristic`, `seis.pick.model_characteristic`, `seis.pick.seisbench.characteristic` and `annotations`, `seis.source.wood_anderson` and `seis.waveform.rotate`. `.to_obspy()` gives a stream.
- `seis.spool()` and `seis.Spool.from_obspy` divide a trace with gaps (masked samples) into a patch for each stretch between them, which they refused before, and leave out text records. The column `patch` of tables counts these patches, not the traces. `seis.Patch.from_obspy`, which gives one patch, refuses gaps and points to `seis.Spool.from_obspy`.
- A trace with a sampling rate of 0 Hz stops every function of a stream, also a picker that does not pick its component. The error names the trace; leave it out of the stream.
- `remove_response` takes an inventory, a network or a list of them, and nothing else in the list.

### Removed

- `seis.read`, `seis.Trace` and `seis.Stream`, and with them `seis.waveform.from_obspy` and `to_obspy`: patches and spools replace them. The waveform guide lists the method of a spool for each of ObsPy's. `seis.spool(obspy.read(path))` takes what ObsPy reads, and `spool.to_obspy()` gives ObsPy's stream for what patches do not do, such as filling gaps.
