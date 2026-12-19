### Added

- StationXML is written in Rust. An inventory read by `seis.read_inventory`, or a selection of it, is written with everything its file has for it, as the file has it: comments, elements of other namespaces, the schema version and the digits of numbers included. Elements out of the order of the FDSN schema are put into it. ObsPy still writes inventories whose ObsPy objects were used, other formats, and StationXML with options.
- `sio.write_stations` writes a station or channel table to StationXML without ObsPy objects. The file names seis as its module.

### Changed

- `sio.write_stations` refuses an elevation or depth that is not finite when it writes a table to StationXML.
- `Inventory.write` writes StationXML to a path atomically, and compressed if the path ends in `.gz`, `.bz2`, `.xz` or `.zst`.
