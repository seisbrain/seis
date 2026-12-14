"""One-dimensional layered velocity models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VelocityModel:
    """
    A 1D model of constant-velocity layers over a half-space.

    Parameters
    ----------
    depth
        Depth of the top of each layer in km, positive down and increasing.
        The last layer is the half-space.
    vp
        P velocity of each layer in km/s.
    vs
        S velocity of each layer in km/s.
    name
        A short model name used in program input files.
    """

    depth: np.ndarray
    vp: np.ndarray
    vs: np.ndarray
    name: str = "aseis"

    def __post_init__(self):
        depth = np.atleast_1d(np.asarray(self.depth, dtype=float))
        vp = np.atleast_1d(np.asarray(self.vp, dtype=float))
        vs = np.atleast_1d(np.asarray(self.vs, dtype=float))
        if not (len(depth) == len(vp) == len(vs)) or len(depth) == 0:
            raise ValueError("depth, vp and vs must be non-empty and equally long")
        if np.any(np.diff(depth) <= 0):
            raise ValueError("layer depths must be strictly increasing")
        if np.any(vp <= 0) or np.any(vs <= 0):
            raise ValueError("velocities must be positive")
        if np.any(vs >= vp):
            raise ValueError("vs must be smaller than vp in every layer")
        if not np.all(np.isfinite(np.concatenate([depth, vp, vs]))):
            raise ValueError("velocity model values must be finite")
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "vp", vp)
        object.__setattr__(self, "vs", vs)

    @classmethod
    def from_vp_vs_ratio(
        cls,
        depth: Sequence[float],
        vp: Sequence[float],
        vp_vs: float | Sequence[float] = 1.73,
        name: str = "aseis",
    ) -> VelocityModel:
        """Create a model from P velocities and a Vp/Vs ratio (scalar or per layer)."""
        vp_array = np.asarray(vp, dtype=float)
        vs_array = vp_array / np.asarray(vp_vs, dtype=float)
        return cls(np.asarray(depth, dtype=float), vp_array, vs_array, name=name)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, name: str = "aseis") -> VelocityModel:
        """Create a model from a DataFrame with depth, vp and vs columns."""
        missing = {"depth", "vp", "vs"} - set(df.columns)
        if missing:
            raise ValueError(f"velocity DataFrame is missing columns {sorted(missing)}")
        return cls(df["depth"].values, df["vp"].values, df["vs"].values, name=name)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the model as a DataFrame with depth, vp and vs columns."""
        return pd.DataFrame({"depth": self.depth, "vp": self.vp, "vs": self.vs})

    def __len__(self) -> int:
        return len(self.depth)

    @property
    def vp_vs(self) -> np.ndarray:
        """Vp/Vs ratio of each layer."""
        return self.vp / self.vs

    def nodes(self, bottom: float, wave: str = "P") -> tuple[np.ndarray, np.ndarray]:
        """
        Return (depth, velocity) points describing the layers as a
        piecewise-linear profile, as used by programs that interpolate
        between points. Interfaces appear as two points at the same depth;
        the half-space extends to ``bottom`` km.
        """
        vel = self.vp if wave.upper() == "P" else self.vs
        if bottom <= self.depth[-1]:
            raise ValueError("bottom must be below the top of the half-space")
        depths, values = [], []
        tops = [*self.depth, bottom]
        for i, v in enumerate(vel):
            depths += [tops[i], tops[i + 1]]
            values += [v, v]
        return np.array(depths), np.array(values)

    def velocity_at(self, depth: float | np.ndarray, wave: str = "P") -> np.ndarray:
        """Return the velocity at the given depth(s) in km."""
        vel = self.vp if wave.upper() == "P" else self.vs
        idx = np.searchsorted(self.depth, np.asarray(depth, dtype=float), side="right")
        return vel[np.clip(idx - 1, 0, len(vel) - 1)]
