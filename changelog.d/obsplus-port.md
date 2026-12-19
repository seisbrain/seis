### Changed

- `core.to_pydantic` returns seis's own pydantic classes, with the names, fields and methods of obsplus's (ported from obsplus 0.3.5). Catalogs of obsplus's classes are still accepted when obsplus is installed, and results attached to them are obsplus's objects.
- Validating an ObsPy waveform id with these classes no longer writes its seed string into the ObsPy object, and takes a missing location code.

### Removed

- obsplus is no longer installed with seis. Install it yourself if you use it.
