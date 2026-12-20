### Added

- `seis.Patch.update(data=x)`: a patch of other samples with the same coordinates and attrs.
- `remove_sensitivity` of `seis.Patch` and `seis.Spool` divides each channel by the sensitivity of its instrument. Ground motion comes out in SI units, also where the sensitivity is for nm/s, and the patch says which motion it is.

### Changed

- Functions of waveforms give a spool for ObsPy's streams and traces, as for a file: `seis.pick.characteristic`, `seis.pick.model_characteristic`, `seis.pick.seisbench.characteristic` and `annotations`, `seis.source.wood_anderson` and `seis.waveform.rotate`. `.to_obspy()` gives a stream.
- `seis.spool()` and `seis.Spool.from_obspy` divide a trace with gaps (masked samples) into a patch for each stretch between them, which they refused before. They leave out log channels (text, or a sampling rate of 0 Hz), with one `ChannelSkippedWarning` that names them. The column `patch` of tables counts these patches, not the traces. `seis.Patch.from_obspy`, which gives one patch, refuses gaps and points to `seis.Spool.from_obspy`.
- `remove_response` of a response in cm, mm, µm or nm gives SI units whatever the spelling of the input units (`CM/SEC**2`, `um/s`), as `remove_sensitivity` does. It left those that ObsPy does not scale as they were, without units.
- `remove_response` takes an inventory, a network or a list of them, and nothing else in the list.

### Removed

- `seis.read`, `seis.Trace` and `seis.Stream`, and with them `seis.waveform.from_obspy` and `to_obspy`: patches and spools replace them. The waveform guide lists the method of a spool for each of ObsPy's. `tr.data = x` is now `patch.update(data=x)`. Codes and start times are coordinates of a patch, and nothing replaces `replace_stats` for them yet: change them in ObsPy's stream before `seis.spool(stream)`, or in `spool.to_obspy()`. `seis.spool(obspy.read(path))` takes what ObsPy reads, and `spool.to_obspy()` gives ObsPy's stream for what patches do not do, such as filling gaps.
