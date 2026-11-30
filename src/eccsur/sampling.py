"""Parameter space definition and training-point design."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import qmc


@dataclass
class ParamSpace:
    """Box in parameter space plus fixed values.

    ``bounds`` maps each free parameter to (low, high); the order of the dict is the column
    order everywhere. ``periodic`` lists free parameters whose range is one full period
    (e.g. an anomaly on [0, 2*pi]); they enter the interpolant as (cos, sin) so that the
    two ends of the range meet.
    """

    bounds: dict[str, tuple[float, float]]
    fixed: dict[str, float] = field(default_factory=dict)
    periodic: tuple[str, ...] = ()

    def __post_init__(self):
        self.bounds = {k: (float(lo), float(hi)) for k, (lo, hi) in self.bounds.items()}
        self.fixed = {k: float(v) for k, v in self.fixed.items()}
        self.periodic = tuple(self.periodic)
        for name, (lo, hi) in self.bounds.items():
            if not hi > lo:
                raise ValueError(f"bad bounds for {name}: ({lo}, {hi})")
        if overlap := set(self.bounds) & set(self.fixed):
            raise ValueError(f"parameters both free and fixed: {sorted(overlap)}")
        if extra := set(self.periodic) - set(self.bounds):
            raise ValueError(f"periodic parameters must be free: {sorted(extra)}")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.bounds)

    @property
    def dim(self) -> int:
        return len(self.bounds)

    @property
    def lows(self) -> np.ndarray:
        return np.array([lo for lo, _ in self.bounds.values()])

    @property
    def highs(self) -> np.ndarray:
        return np.array([hi for _, hi in self.bounds.values()])

    def to_unit(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(X) - self.lows) / (self.highs - self.lows)

    def from_unit(self, U: np.ndarray) -> np.ndarray:
        return self.lows + np.atleast_2d(U) * (self.highs - self.lows)

    def contains(self, X: np.ndarray, tol: float = 1e-12) -> np.ndarray:
        U = self.to_unit(X)
        return np.all((U >= -tol) & (U <= 1 + tol), axis=1)

    def features(self, X: np.ndarray) -> np.ndarray:
        """Interpolation coordinates: unit cube, with periodic axes mapped onto a circle."""
        U = self.to_unit(X)
        cols = []
        for j, name in enumerate(self.names):
            if name in self.periodic:
                ang = 2.0 * np.pi * U[:, j]
                cols += [0.5 + 0.5 * np.cos(ang), 0.5 + 0.5 * np.sin(ang)]
            else:
                cols.append(U[:, j])
        return np.column_stack(cols)

    def as_dicts(self, X: np.ndarray) -> list[dict]:
        return [{**self.fixed, **dict(zip(self.names, map(float, row)))} for row in np.atleast_2d(X)]

    def sample(self, n: int, method: str = "sobol", seed: int | None = None,
               include_corners: bool = False) -> np.ndarray:
        """Draw ``n`` points. ``method``: sobol, halton, lhs, uniform."""
        rng_seed = None if seed is None else int(seed)
        if method == "sobol":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # balance warning for n != 2^m
                U = qmc.Sobol(self.dim, scramble=True, seed=rng_seed).random(n)
        elif method == "halton":
            U = qmc.Halton(self.dim, scramble=True, seed=rng_seed).random(n)
        elif method == "lhs":
            U = qmc.LatinHypercube(self.dim, seed=rng_seed).random(n)
        elif method == "uniform":
            U = np.random.default_rng(rng_seed).random((n, self.dim))
        else:
            raise ValueError(f"unknown sampling method {method!r}")
        if include_corners:
            U = np.vstack([self.corners_unit(), U])
        return self.from_unit(U)

    def corners_unit(self) -> np.ndarray:
        """Corners of the unit cube, skipping periodic axes (their ends coincide)."""
        axes = [[0.0] if name in self.periodic else [0.0, 1.0] for name in self.names]
        return np.array(list(itertools.product(*axes)), dtype=float)

    def to_json(self) -> dict:
        return {"bounds": {k: list(v) for k, v in self.bounds.items()},
                "fixed": dict(self.fixed), "periodic": list(self.periodic)}

    @classmethod
    def from_json(cls, d: dict) -> "ParamSpace":
        return cls({k: tuple(v) for k, v in d["bounds"].items()}, d.get("fixed", {}),
                   tuple(d.get("periodic", ())))
