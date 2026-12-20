### Changed

- `sio.read_stations` reads StationXML into a channel table without ObsPy, so programs run on StationXML and QuakeML files without it. The few documents that seis's reader leaves to ObsPy (other encodings, values that are not numbers) still need it, as do inventories and waveforms.
