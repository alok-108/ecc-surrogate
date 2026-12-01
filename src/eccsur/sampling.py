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

    ``polar = (radius, angle)`` pairs an eccentricity with its anomaly. They then enter the
    interpolant as (e cos l, e sin l) / e_max, which is smooth through e = 0 (where the
    anomaly stops mattering). The angle's range must be one period.
    """

    bounds: dict[str, tuple[float, float]]
    fixed: dict[str, float] = field(default_factory=dict)
    periodic: tuple[str, ...] = ()
    polar: tuple[str, str] | None = None

    def __post_init__(self):
        self.bounds = {k: (float(lo), float(hi)) for k, (lo, hi) in self.bounds.items()}
        self.fixed = {k: float(v) for k, v in self.fixed.items()}
        self.periodic = tuple(self.periodic)
        self.polar = tuple(self.polar) if self.polar else None
        for name, (lo, hi) in self.bounds.items():
            if not hi > lo:
                raise ValueError(f"bad bounds for {name}: ({lo}, {hi})")
        if overlap := set(self.bounds) & set(self.fixed):
            raise ValueError(f"parameters both free and fixed: {sorted(overlap)}")
        if extra := set(self.periodic) - set(self.bounds):
            raise ValueError(f"periodic parameters must be free: {sorted(extra)}")
        if self.polar:
            if len(self.polar) != 2 or not set(self.polar) <= set(self.bounds):
                raise ValueError("polar must name two free parameters (radius, angle)")
            if set(self.polar) & set(self.periodic):
                raise ValueError("a polar pair cannot also be listed as periodic")
            if self.bounds[self.polar[0]][0] < 0:
                raise ValueError("polar radius must be non-negative")

    def _wrap_angles(self, X: np.ndarray) -> np.ndarray:
        X = np.array(np.atleast_2d(X), dtype=float)
        angles = list(self.periodic) + ([self.polar[1]] if self.polar else [])
        for name in angles:
            j = self.names.index(name)
            lo, hi = self.bounds[name]
            X[:, j] = lo + np.mod(X[:, j] - lo, hi - lo)
        return X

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
        U = self.to_unit(self._wrap_angles(X))
        return np.all((U >= -tol) & (U <= 1 + tol), axis=1)

    def features(self, X: np.ndarray, spin_basis: str | None = None,
                 scales=None) -> np.ndarray:
        """Interpolation coordinates: unit cube, periodic axes on a circle, polar pair as (x, y).

        ``spin_basis="eff"`` replaces (chi1, chi2) by chi_eff = (q chi1 + chi2) / (1 + q) and
        chi_a = (chi1 - chi2) / 2, both scaled with the chi1 bounds. The waveform depends mostly
        on chi_eff. ``scales`` multiplies the feature columns (anisotropic length scales).
        """
        X = self._wrap_angles(X)
        U = self.to_unit(X)
        cols = []
        for j, name in enumerate(self.names):
            if self.polar and name == self.polar[0]:
                r = X[:, j] / self.bounds[name][1]
                ang = X[:, self.names.index(self.polar[1])]
                cols += [0.5 + 0.5 * r * np.cos(ang), 0.5 + 0.5 * r * np.sin(ang)]
            elif self.polar and name == self.polar[1]:
                continue
            elif name in self.periodic:
                ang = 2.0 * np.pi * U[:, j]
                cols += [0.5 + 0.5 * np.cos(ang), 0.5 + 0.5 * np.sin(ang)]
            elif spin_basis == "eff" and name in ("chi1", "chi2") and {"chi1", "chi2"} <= set(self.names):
                if name == "chi2":
                    continue
                lo, hi = self.bounds["chi1"]
                c1, c2 = X[:, j], X[:, self.names.index("chi2")]
                q = X[:, self.names.index("q")] if "q" in self.names else self.fixed["q"]
                chi_eff = (q * c1 + c2) / (1.0 + q)
                chi_a = 0.5 * (c1 - c2)
                cols += [(chi_eff - lo) / (hi - lo), 0.5 + chi_a / (hi - lo)]
            else:
                cols.append(U[:, j])
        F = np.column_stack(cols)
        if scales is not None:
            F = F * np.asarray(scales, dtype=float)
        return F

    def feature_groups(self, spin_basis: str | None = None) -> np.ndarray:
        """Group id of every feature column (columns of one polar/periodic pair share a scale)."""
        groups, g = [], 0
        for name in self.names:
            if self.polar and name == self.polar[0]:
                groups += [g, g]
                g += 1
            elif self.polar and name == self.polar[1]:
                continue
            elif name in self.periodic:
                groups += [g, g]
                g += 1
            elif spin_basis == "eff" and name in ("chi1", "chi2") and {"chi1", "chi2"} <= set(self.names):
                if name == "chi2":
                    continue
                groups += [g, g + 1]
                g += 2
            else:
                groups.append(g)
                g += 1
        return np.array(groups)

    def without(self, names) -> "ParamSpace":
        """The same space with the given free parameters removed."""
        names = set(names)
        bounds = {k: v for k, v in self.bounds.items() if k not in names}
        polar = self.polar if self.polar and not (set(self.polar) & names) else None
        return ParamSpace(bounds, dict(self.fixed), tuple(p for p in self.periodic if p not in names), polar)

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
        angles = set(self.periodic) | ({self.polar[1]} if self.polar else set())
        axes = [[0.0] if name in angles else [0.0, 1.0] for name in self.names]
        return np.array(list(itertools.product(*axes)), dtype=float)

    def to_json(self) -> dict:
        return {"bounds": {k: list(v) for k, v in self.bounds.items()},
                "fixed": dict(self.fixed), "periodic": list(self.periodic),
                "polar": list(self.polar) if self.polar else None}

    @classmethod
    def from_json(cls, d: dict) -> "ParamSpace":
        return cls({k: tuple(v) for k, v in d["bounds"].items()}, d.get("fixed", {}),
                   tuple(d.get("periodic", ())), d.get("polar"))
