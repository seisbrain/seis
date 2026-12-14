"""Running the original PyOcto (``pyocto==0.2.2`` from PyPI) in process."""

from __future__ import annotations

import importlib
import importlib.metadata
from types import ModuleType

import pandas as pd

#: The version the port translates and is compared with.
VERSION = "0.2.2"


def load() -> ModuleType | None:
    """The original ``pyocto`` module, None unless version :data:`VERSION`
    is installed."""
    try:
        if importlib.metadata.version("pyocto") != VERSION:
            return None
        return importlib.import_module("pyocto")
    except ImportError:
        return None


def available() -> bool:
    """Whether the original is installed (see :func:`load`)."""
    return load() is not None


def associate(
    picks: pd.DataFrame,
    stations: pd.DataFrame,
    velocity_model,
    *,
    n_threads: int = 1,
    **config,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The original's ``OctoAssociator(velocity_model=velocity_model,
    n_threads=n_threads, **config).associate(picks, stations)``.

    ``velocity_model`` is a model of the original module (from
    :func:`load`), or ``("0d", p_velocity, s_velocity, tolerance[,
    association_cutoff_distance])`` or ``("1d", path, tolerance[, ...])``
    for its ``VelocityModel0D`` and ``VelocityModel1D``.
    """
    pyocto = load()
    if pyocto is None:
        raise RuntimeError(f"pyocto=={VERSION} is not installed")
    velocity_model = _model(pyocto, velocity_model)
    if "velocity_model_location" in config:
        config["velocity_model_location"] = _model(
            pyocto, config["velocity_model_location"]
        )
    assoc = pyocto.OctoAssociator(
        velocity_model=velocity_model, n_threads=n_threads, **config
    )
    return assoc.associate(picks, stations)


def _model(pyocto: ModuleType, model):
    """An original model of a ``("0d" | "1d", *args)`` tuple, else ``model``."""
    if not isinstance(model, tuple):
        return model
    kind, *args = model
    return {"0d": pyocto.VelocityModel0D, "1d": pyocto.VelocityModel1D}[kind](*args)
