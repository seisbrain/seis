### Added

- StationXML is written in Rust. An inventory, or a selection of it, is written with everything its file has for it, as the file has it: comments, elements of other namespaces, the schema version and the digits of numbers included. Elements out of the order of the FDSN schema are put into it.
- `seis.read_inventory` reads StationXML compressed by xz or zstd, and StationXML compressed by gzip or bzip2 in Rust.
- `sio.write_stations` writes a station or channel table to StationXML without ObsPy. The file names seis as its module.

### Changed

- StationXML and QuakeML documents with elements nested deeper than 256, which lxml refuses too, are refused: deep ones could end the process.
- `sio.write_stations` refuses an elevation or depth that is not finite when it writes a table to StationXML.
- `Inventory.write` writes StationXML to a path atomically, and compressed if the path ends in `.gz`, `.bz2`, `.xz` or `.zst`.
