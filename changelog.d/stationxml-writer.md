### Added

- StationXML is written in Rust. An inventory read by `seis.read_inventory`, or a selection of it, is written with everything its file has for it, as the file has it: comments, elements of other namespaces, the schema version and the digits of numbers included. Elements out of the order of the FDSN schema are put into it. ObsPy still writes inventories whose ObsPy objects were used (its StationXML leaves out some of what a file has; `Inventory.write` says what), other formats, and StationXML with options.
- `seis.read_inventory` reads StationXML compressed by xz or zstd, and StationXML compressed by gzip or bzip2 in Rust.
- `sio.write_stations` writes a station or channel table to StationXML without ObsPy. The file names seis as its module.

### Changed

- `get_channel_metadata`, `get_coordinates` and `get_orientation` of an inventory read from StationXML return plain numbers, without the uncertainties ObsPy attaches to them, and `core.channel_table` reads such an inventory without building ObsPy objects.
- StationXML and QuakeML documents with elements nested deeper than 256, which lxml refuses too, are refused: deep ones could end the process.
- `sio.write_stations` refuses an elevation or depth that is not finite when it writes a table to StationXML.
- `Inventory.write` writes StationXML to a path atomically, and compressed if the path ends in `.gz`, `.bz2`, `.xz` or `.zst`.
