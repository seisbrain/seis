### Changed

- `seis.Spool.write()` refuses a folder or file within the directory that the spool was opened from, and names both. Filtered files written there became part of the archive at its next `update()`, and `chunk()` joined them with the recordings without a warning (#171).
