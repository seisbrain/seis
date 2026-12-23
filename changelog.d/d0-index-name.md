### Changed

- The index that `seis.spool()` keeps in a directory has a name of its own, `.dasrust_index_rust.sqlite3`. A directory indexed by an earlier version is scanned once more when it is first opened. The old file, `.dasrust_index.sqlite3`, is left alone: the Python package dasrust uses it, and it can be deleted where that is not used.
- Where an archive became read-only before its first indexing was finished, the error says "Cannot write the index", with the file and the reason. Open such a directory once where it can be written, or give `seis.spool()` the paths of the files.
