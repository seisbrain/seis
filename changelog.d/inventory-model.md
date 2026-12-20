### Changed

- `sio.write_stations` writes the columns `azimuth`, `dip`, `sampling_rate` and `site` of a table to StationXML, if it has them. They were left out.
- The `ValueError` for a StationXML file that cannot be read names the file and what is wrong in it. Some such files gave ObsPy's `TypeError` without the file's name.
- StationXML files with codes or e-mail addresses outside ASCII are read without ObsPy.
