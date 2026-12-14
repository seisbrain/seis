"""
Wrappers that run the original compiled programs (Fortran/C) as
subprocesses.

They are the reference implementations against which the Rust rewrites in
:mod:`aseis` are tested. The programs are not part of aseis wheels; build
them with ``scripts/build_reference.sh`` and point ``ASEIS_BIN_DIR`` at the
installed ``bin`` directory.
"""
