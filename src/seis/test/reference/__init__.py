"""
Wrappers that run the original compiled programs (Fortran/C) as
subprocesses.

They are the reference implementations against which the Rust rewrites in
`seis` are tested. The programs are not part of seis wheels; build
them with ``scripts/build_reference.sh`` and point ``SEIS_BIN_DIR`` at the
installed ``bin`` directory.

Only what the API reference lists is stable, which is nothing of these
wrappers: they serve the tests of seis and change with them.
"""
