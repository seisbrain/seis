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


def km_model(model):
    """
    A 1D velocity model of seis (m, m/s) in the originals' units: layer
    tops in km, velocities in km/s, for the wrappers that write it into the
    original programs' files. It is no model for seis, which refuses km/s.
    """
    from seis.core.velocity import check_layered_model

    return check_layered_model(model)[["depth", "vp", "vs"]] / 1000.0
