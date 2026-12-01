"""Parameter space definition and training-point design."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import qmc


def peters_flux_enhancement(e: np.ndarray | float) -> np.ndarray:
    """Peters (1964) quadrupole GW energy-flux enhancement factor ``F(e) - 1``.

    ``(1 + 73/24 e^2 + 37/96 e^4) / (1 - e^2)^(7/2) - 1`` is C^infinity smooth at ``e = 0``,
    depends only on even powers of ``e`` (invariant to mean anomaly), and is algebraically
    independent of degree-2 monomials in ``(e cos l, e sin l)``.
    """
    e2 = np.clip(np.asarray(e, dtype=float) ** 2, 0.0, 0.95)
    return (1.0 + (73.0 / 24.0) * e2 + (37.0 / 96.0) * (e2 * e2)) / ((1.0 - e2) ** 3.5) - 1.0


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
                 scales=None, feature_map: str | None = None) -> np.ndarray:
        """Interpolation coordinates: unit cube, periodic axes on a circle, polar pair as (x, y).

        ``spin_basis="eff"`` replaces (chi1, chi2) by chi_eff = (q chi1 + chi2) / (1 + q) and
        chi_a = (chi1 - chi2) / 2, both scaled with the chi1 bounds.

        ``feature_map="peters_pn"`` embeds the parameters onto the smooth General-Relativity
        post-Newtonian + Peters-flux manifold:
        - ``q`` -> normalised ``1 / nu = (1 + q)^2 / q`` (0PN inspiral timescale scaling),
        - ``(chi1, chi2)`` -> 1.5PN reduced spin ``chi_PN = chi_eff - (38/113) nu (chi1 + chi2)``
          and ``chi_a = (chi1 - chi2) / 2``,
        - ``ecc`` -> keeps ``(e cos l, e sin l)`` and appends the normalised Peters (1964)
          quadrupole flux enhancement ``F_Peters(e) / F_Peters(e_max)``, making a degree-2
          polyharmonic tail exact for ``F_Peters(e) / nu``, ``chi_PN F_Peters(e)``, and
          ``F_Peters(e)^2`` while remaining C^infinity smooth through ``e = 0``.

        ``scales`` multiplies the feature columns (anisotropic length scales).
        """
        if feature_map not in (None, "default", "peters_pn", "peters_pn_odd"):
            raise ValueError(
                f"unknown feature_map {feature_map!r}; expected None, 'default', 'peters_pn', or 'peters_pn_odd'"
            )
        use_peters = feature_map in ("peters_pn", "peters_pn_odd")
        odd_mass = feature_map == "peters_pn_odd"
        X = self._wrap_angles(X)
        U = self.to_unit(X)
        cols = []
        extra_peters: np.ndarray | None = None
        for j, name in enumerate(self.names):
            if self.polar and name == self.polar[0]:
                e_hi = self.bounds[name][1]
                r = X[:, j] / e_hi
                ang = X[:, self.names.index(self.polar[1])]
                cols += [0.5 + 0.5 * r * np.cos(ang), 0.5 + 0.5 * r * np.sin(ang)]
                if use_peters and e_hi > 0.0:
                    norm = float(peters_flux_enhancement(e_hi))
                    if norm > 0.0:
                        extra_peters = peters_flux_enhancement(X[:, j]) / norm
            elif self.polar and name == self.polar[1]:
                continue
            elif name in self.periodic:
                ang = 2.0 * np.pi * U[:, j]
                cols += [0.5 + 0.5 * np.cos(ang), 0.5 + 0.5 * np.sin(ang)]
            elif use_peters and name == "q":
                q_lo, q_hi = self.bounds["q"]
                if odd_mass:
                    # Antisymmetric mass-ratio coordinate delta = (q-1)/(q+1): smooth & linear
                    # for odd-m modes (2,1),(3,3) through q = 1 (avoids sqrt(1/nu - 4) singularity).
                    val = (X[:, j] - 1.0) / (X[:, j] + 1.0)
                    v_lo = (q_lo - 1.0) / (q_lo + 1.0)
                    v_hi = (q_hi - 1.0) / (q_hi + 1.0)
                else:
                    # Symmetric 0PN inspiral timescale coordinate 1/nu = (1+q)^2 / q for even-m modes.
                    val = (1.0 + X[:, j]) ** 2 / X[:, j]
                    v_lo = (1.0 + q_lo) ** 2 / q_lo
                    v_hi = (1.0 + q_hi) ** 2 / q_hi
                cols.append((val - v_lo) / (v_hi - v_lo))
            elif (use_peters or spin_basis == "eff") and name in ("chi1", "chi2") and {"chi1", "chi2"} <= set(self.names):
                if name == "chi2":
                    continue
                lo, hi = self.bounds["chi1"]
                c1, c2 = X[:, j], X[:, self.names.index("chi2")]
                q = X[:, self.names.index("q")] if "q" in self.names else self.fixed["q"]
                chi_eff = (q * c1 + c2) / (1.0 + q)
                chi_a = 0.5 * (c1 - c2)
                if use_peters:
                    nu = q / (1.0 + q) ** 2
                    chi_lead = chi_eff - (38.0 / 113.0) * nu * (c1 + c2)
                else:
                    chi_lead = chi_eff
                cols += [(chi_lead - lo) / (hi - lo), 0.5 + chi_a / (hi - lo)]
            else:
                cols.append(U[:, j])
                if use_peters and name == "ecc" and self.bounds[name][1] > 0.0:
                    norm = float(peters_flux_enhancement(self.bounds[name][1]))
                    if norm > 0.0:
                        extra_peters = peters_flux_enhancement(X[:, j]) / norm
        if extra_peters is not None:
            cols.append(extra_peters)
        F = np.column_stack(cols)
        if scales is not None:
            F = F * np.asarray(scales, dtype=float)
        return F

    def feature_groups(self, spin_basis: str | None = None,
                       feature_map: str | None = None) -> np.ndarray:
        """Group id of every feature column (columns of one polar/periodic pair share a scale)."""
        if feature_map not in (None, "default", "peters_pn", "peters_pn_odd"):
            raise ValueError(f"unknown feature_map {feature_map!r}")
        use_peters = feature_map in ("peters_pn", "peters_pn_odd")
        groups, g = [], 0
        has_peters = False
        for name in self.names:
            if self.polar and name == self.polar[0]:
                groups += [g, g]
                g += 1
                if use_peters and self.bounds[name][1] > 0.0:
                    has_peters = True
            elif self.polar and name == self.polar[1]:
                continue
            elif name in self.periodic:
                groups += [g, g]
                g += 1
            elif (use_peters or spin_basis == "eff") and name in ("chi1", "chi2") and {"chi1", "chi2"} <= set(self.names):
                if name == "chi2":
                    continue
                groups += [g, g + 1]
                g += 2
            else:
                groups.append(g)
                g += 1
                if use_peters and name == "ecc" and self.bounds[name][1] > 0.0:
                    has_peters = True
        if has_peters:
            groups.append(g)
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
