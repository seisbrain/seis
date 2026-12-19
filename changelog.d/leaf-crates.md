### Changed

- Validation messages of HASH, of the location programs and of the size limits have one form, `<name>[<row>]: <rule>, got <value>`, e.g. `events.latitude[3]: must be finite and from -90 to 90, got NaN`. Which inputs are valid, and the exceptions, are as before; of several invalid values, another may be named first.
