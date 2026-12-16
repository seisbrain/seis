"""
Wrappers that run the original compiled programs (Fortran/C) as
subprocesses.

They are the reference implementations against which the Rust rewrites in
`aseis` are tested. The programs are not part of aseis wheels; build
them with ``scripts/build_reference.sh`` and point ``ASEIS_BIN_DIR`` at the
installed ``bin`` directory.
"""


def km_model(model):
    """
    A 1D velocity model of aseis (m, m/s) in the originals' units: layer
    tops in km, velocities in km/s, for the wrappers that write it into the
    original programs' files.
    """
    from aseis.core.velocity import check_layered_model, layered_model

    model = check_layered_model(model)
    return layered_model(
        *(model[n].values / 1000.0 for n in ("depth", "vp", "vs")),
        name=model.attrs["name"],
    )
