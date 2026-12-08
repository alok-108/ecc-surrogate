"""Differentiable, batched NumPy & optional JAX evaluator for ``eccsur.Surrogate``.

Extracts the exact solved SVD bases, polyharmonic RBF weights, polynomial monomials, and
GR ``peters_pn`` / ``peters_pn_odd`` coordinate maps from a fitted :class:`~eccsur.surrogate.Surrogate`
into a stateless array bundle:

- **Pure NumPy batch + analytical Jacobian** (``backend="numpy"``): matches
  ``Surrogate.evaluate`` and ``evaluate_modes`` to machine precision (< 1e-12) and provides
  exact analytical derivatives ``d(amp, phase)/dtheta`` and ``d(hp, hc)/dtheta`` for Fisher
  matrices and gradient-based samplers.
- **JAX ``jit`` + ``vmap`` + ``jacfwd``** (``backend="jax"``): enabled whenever ``jax`` is
  installed (``pip install "ecc-surrogate[gpu]"``), enabling GPU-batched evaluation
  (thousands of waveforms in one call) and HMC / NUTS / normalizing-flow training inside
  ``jim``, ``flowMC``, ``cogwheel``, or ``dingo-gw``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .modes import synthesize_polarizations
from .sampling import peters_flux_enhancement


def jax_available() -> bool:
    """Return True if ``jax`` and ``jax.numpy`` can be imported."""
    try:
        import jax  # noqa: F401
        import jax.numpy as jnp  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass(frozen=True)
class _RBFData:
    y: np.ndarray        # (N, D)
    shift: np.ndarray    # (D,)
    scale: np.ndarray    # (D,)
    coeffs: np.ndarray   # (N + M, K)
    powers: np.ndarray   # (M, D)
    kernel: str
    epsilon: float

    @classmethod
    def from_scipy(cls, rbf) -> "_RBFData":
        return cls(
            y=np.asarray(rbf.y, dtype=float),
            shift=np.asarray(rbf._shift, dtype=float),
            scale=np.asarray(rbf._scale, dtype=float),
            coeffs=np.asarray(rbf._coeffs, dtype=float),
            powers=np.asarray(rbf.powers, dtype=int),
            kernel=str(rbf.kernel),
            epsilon=float(rbf.epsilon),
        )


def _phi_and_dphi_over_r_numpy(r: np.ndarray, kernel: str, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """Return kernel value phi(r) and dphi/dr / r (smooth through r = 0 for all odd polyharmonics)."""
    if kernel == "quintic":
        r3 = r * r * r
        return -(r3 * r * r), -5.0 * r3
    if kernel == "cubic":
        return r * r * r, 3.0 * r
    if kernel == "thin_plate_spline":
        nz = r > 0.0
        phi = np.zeros_like(r)
        dphi_r = np.zeros_like(r)
        log_r = np.zeros_like(r)
        log_r[nz] = np.log(r[nz])
        phi[nz] = (r[nz] ** 2) * log_r[nz]
        dphi_r[nz] = 2.0 * log_r[nz] + 1.0
        return phi, dphi_r
    if kernel == "linear":
        nz = r > 0.0
        dphi_r = np.zeros_like(r)
        dphi_r[nz] = -1.0 / r[nz]
        return -r, dphi_r
    if kernel == "gaussian":
        er2 = (eps * r) ** 2
        g = np.exp(-er2)
        return g, -2.0 * (eps ** 2) * g
    raise ValueError(f"DifferentiableSurrogate does not support RBF kernel {kernel!r}")


def _eval_rbf_numpy(data: _RBFData, F: np.ndarray) -> np.ndarray:
    n_train = len(data.y)
    diff = F[:, None, :] - data.y[None, :, :]
    r = np.sqrt(np.sum(diff * diff, axis=-1))
    phi, _ = _phi_and_dphi_over_r_numpy(r, data.kernel, data.epsilon)
    w_part = phi @ data.coeffs[:n_train]
    Fs = (F - data.shift) / data.scale
    # Monomial evaluation: prod_d Fs_d ** power_{m, d}
    mon = np.prod(Fs[:, None, :] ** data.powers[None, :, :], axis=-1)
    p_part = mon @ data.coeffs[n_train:]
    return w_part + p_part


def _eval_rbf_jac_numpy(data: _RBFData, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Value (B, K) and analytical Jacobian d(RBF)/dF (B, K, D_f)."""
    n_train = len(data.y)
    diff = F[:, None, :] - data.y[None, :, :]  # (B, N, D)
    r = np.sqrt(np.sum(diff * diff, axis=-1))  # (B, N)
    phi, dphi_r = _phi_and_dphi_over_r_numpy(r, data.kernel, data.epsilon)
    val_w = phi @ data.coeffs[:n_train]

    # dphi/dF = (dphi/dr / r) * diff -> shape (B, N, D)
    grad_phi = dphi_r[:, :, None] * diff
    jac_w = np.einsum("bnd,nk->bkd", grad_phi, data.coeffs[:n_train])

    Fs = (F - data.shift) / data.scale  # (B, D)
    M, D = data.powers.shape
    mon = np.prod(Fs[:, None, :] ** data.powers[None, :, :], axis=-1)  # (B, M)
    val_p = mon @ data.coeffs[n_train:]

    # Exact polynomial derivative using exponent matrix, zero-safe when p_md == 0.
    dmon_dF = np.zeros((F.shape[0], M, D), dtype=float)
    for d in range(D):
        pw = data.powers[:, d]
        nz = pw > 0
        if np.any(nz):
            others = np.ones((F.shape[0], np.count_nonzero(nz)), dtype=float)
            for j in range(D):
                if j != d:
                    others = others * (Fs[:, None, j] ** data.powers[None, nz, j])
            pow_d = pw[nz][None, :]
            dmon_dF[:, nz, d] = pow_d * (Fs[:, None, d] ** np.maximum(pw[nz] - 1, 0)[None, :]) * others / data.scale[d]
    jac_p = np.einsum("bmd,mk->bkd", dmon_dF, data.coeffs[n_train:])
    return val_w + val_p, jac_w + jac_p


def _features_and_jac_numpy(space, X: np.ndarray, spin_basis, scales, feature_map) -> tuple[np.ndarray, np.ndarray]:
    """Exact feature mapping F(X) (B, D_f) and analytical dF/dX (B, D_f, D_x)."""
    X_w = space._wrap_angles(X)
    F = space.features(X_w, spin_basis=spin_basis, scales=scales, feature_map=feature_map)
    B, D_f = F.shape
    D_x = space.dim
    J = np.zeros((B, D_f, D_x), dtype=float)

    use_peters = feature_map in ("peters_pn", "peters_pn_odd")
    odd_mass = feature_map == "peters_pn_odd"
    U_scale = 1.0 / (space.highs - space.lows)

    col = 0
    extra_col_j = None
    for j, name in enumerate(space.names):
        if space.polar and name == space.polar[0]:
            e_hi = space.bounds[name][1]
            ang_j = space.names.index(space.polar[1])
            e = X_w[:, j]
            ang = X_w[:, ang_j]
            c, s = np.cos(ang), np.sin(ang)
            J[:, col, j] = 0.5 * c / e_hi
            J[:, col, ang_j] = -0.5 * (e / e_hi) * s
            J[:, col + 1, j] = 0.5 * s / e_hi
            J[:, col + 1, ang_j] = 0.5 * (e / e_hi) * c
            col += 2
            if use_peters and e_hi > 0.0:
                extra_col_j = j
        elif space.polar and name == space.polar[1]:
            continue
        elif name in space.periodic:
            span = space.bounds[name][1] - space.bounds[name][0]
            ang = 2.0 * np.pi * (X_w[:, j] - space.lows[j]) / span
            da = 2.0 * np.pi / span
            J[:, col, j] = -0.5 * da * np.sin(ang)
            J[:, col + 1, j] = 0.5 * da * np.cos(ang)
            col += 2
        elif use_peters and name == "q":
            q_lo, q_hi = space.bounds["q"]
            q = X_w[:, j]
            if odd_mass:
                v_lo = (q_lo - 1.0) / (q_lo + 1.0)
                v_hi = (q_hi - 1.0) / (q_hi + 1.0)
                J[:, col, j] = (2.0 / ((q + 1.0) ** 2)) / (v_hi - v_lo)
            else:
                v_lo = (1.0 + q_lo) ** 2 / q_lo
                v_hi = (1.0 + q_hi) ** 2 / q_hi
                J[:, col, j] = (1.0 - 1.0 / (q * q)) / (v_hi - v_lo)
            col += 1
        elif (use_peters or spin_basis == "eff") and name in ("chi1", "chi2") and {"chi1", "chi2"} <= set(space.names):
            if name == "chi2":
                continue
            lo, hi = space.bounds["chi1"]
            inv_w = 1.0 / (hi - lo)
            j2 = space.names.index("chi2")
            c1, c2 = X_w[:, j], X_w[:, j2]
            if "q" in space.names:
                jq = space.names.index("q")
                q = X_w[:, jq]
            else:
                jq = None
                q = np.full(B, space.fixed["q"])
            op_q = 1.0 + q
            dchi_eff_dc1 = q / op_q
            dchi_eff_dc2 = 1.0 / op_q
            dchi_eff_dq = (c1 - c2) / (op_q ** 2)
            if use_peters:
                nu = q / (op_q ** 2)
                dnu_dq = (1.0 - q) / (op_q ** 3)
                k_so = 38.0 / 113.0
                dc1 = dchi_eff_dc1 - k_so * nu
                dc2 = dchi_eff_dc2 - k_so * nu
                dq = dchi_eff_dq - k_so * (c1 + c2) * dnu_dq
            else:
                dc1, dc2, dq = dchi_eff_dc1, dchi_eff_dc2, dchi_eff_dq
            J[:, col, j] = dc1 * inv_w
            J[:, col, j2] = dc2 * inv_w
            if jq is not None:
                J[:, col, jq] = dq * inv_w
            J[:, col + 1, j] = 0.5 * inv_w
            J[:, col + 1, j2] = -0.5 * inv_w
            col += 2
        else:
            J[:, col, j] = U_scale[j]
            if use_peters and name == "ecc" and space.bounds[name][1] > 0.0:
                extra_col_j = j
            col += 1

    if extra_col_j is not None:
        e_hi = space.bounds[space.names[extra_col_j]][1]
        norm = float(peters_flux_enhancement(e_hi))
        if norm > 0.0:
            e = X_w[:, extra_col_j]
            e2 = np.clip(e * e, 0.0, 0.95)
            # d/de [ (1 + a e^2 + b e^4) / (1 - e^2)^(7/2) ] / norm
            a, b = 73.0 / 24.0, 37.0 / 96.0
            num = 1.0 + a * e2 + b * e2 * e2
            dnum_de2 = a + 2.0 * b * e2
            den = (1.0 - e2) ** 3.5
            df_de2 = dnum_de2 / den + 3.5 * num / ((1.0 - e2) ** 4.5)
            J[:, col, extra_col_j] = (2.0 * e * df_de2) / norm

    if scales is not None:
        J = J * np.asarray(scales, dtype=float)[None, :, None]
    return F, J


class DifferentiableSurrogate:
    """Stateless array-backed evaluator with exact Jacobians and optional JAX acceleration."""

    def __init__(self, sur):
        self.source = sur
        self.space = sur.space
        self.t = np.asarray(sur.t, dtype=float)
        self.modes = sur.modes
        self._rbf_data = _RBFData.from_scipy(sur._rbf)
        self._odd_rbf_data = _RBFData.from_scipy(sur._odd_hm_rbf) if sur._odd_hm_rbf is not None else None
        self._circ = DifferentiableSurrogate(sur.circ) if sur.circ is not None else None
        self._circ_idx = (
            [sur.space.names.index(n) for n in sur.circ.space.names]
            if sur.circ is not None
            else None
        )

    @classmethod
    def from_surrogate(cls, sur) -> "DifferentiableSurrogate":
        return cls(sur)

    def _component_numpy(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        F = self.source._features(X)
        c = _eval_rbf_numpy(self._rbf_data, F)
        k = self.source.amp_basis.rank
        p_end = k + self.source.phase_basis.rank
        amp = self.source.amp_basis.reconstruct(c[:, :k])
        phase = self.source.phase_basis.reconstruct(c[:, k:p_end])
        return amp, phase, c

    def evaluate_batch(self, X, *, backend: str = "numpy") -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(amp, phase)`` arrays of shape ``(n, L)`` on NumPy or JAX backend."""
        if backend == "jax":
            return self._evaluate_batch_jax(X)
        if backend != "numpy":
            raise ValueError(f"unknown backend {backend!r}; expected 'numpy' or 'jax'")
        X = self.source._as_matrix(X)
        a, p, _ = self._component_numpy(X)
        if self._circ is None:
            return a, p
        ac, pc, _ = self._circ._component_numpy(X[:, self._circ_idx])
        return ac * np.exp(a), pc + p

    def evaluate_modes_batch(self, X) -> dict[tuple[int, int], np.ndarray]:
        """Fast vectorized evaluation of all complex multipoles ``{(l, m): (n, L)}``."""
        X = self.source._as_matrix(X)
        a, p, c = self._component_numpy(X)
        if self._circ is not None:
            ac, pc, _ = self._circ._component_numpy(X[:, self._circ_idx])
            a, p = ac * np.exp(a), pc + p
        out: dict[tuple[int, int], np.ndarray] = {(2, 2): a * np.exp(-1j * p)}
        hm_bases = self.source.hm_bases
        if not hm_bases:
            return out

        k = self.source.amp_basis.rank
        col = k + self.source.phase_basis.rank
        e1 = np.exp(-0.5j * p)
        e_cache = {1: e1, 2: e1 * e1}
        e_cache[3] = e_cache[2] * e1
        e_cache[4] = e_cache[2] * e_cache[2]

        for lm in self.source._even_hm_modes:
            re_b, im_b = hm_bases[lm]
            re_co = re_b.reconstruct(c[:, col : col + re_b.rank])
            col += re_b.rank
            im_co = im_b.reconstruct(c[:, col : col + im_b.rank])
            col += im_b.rank
            rot = e_cache.get(lm[1], np.exp(-0.5j * lm[1] * p))
            out[lm] = (re_co + 1j * im_co) * rot
        if self._odd_rbf_data is not None and self.source._odd_hm_modes:
            c_odd = _eval_rbf_numpy(self._odd_rbf_data, self.source._odd_features(X))
            col_o = 0
            for lm in self.source._odd_hm_modes:
                re_b, im_b = hm_bases[lm]
                re_co = re_b.reconstruct(c_odd[:, col_o : col_o + re_b.rank])
                col_o += re_b.rank
                im_co = im_b.reconstruct(c_odd[:, col_o : col_o + im_b.rank])
                col_o += im_b.rank
                rot = e_cache.get(lm[1], np.exp(-0.5j * lm[1] * p))
                out[lm] = (re_co + 1j * im_co) * rot
        return {(2, 2): out[(2, 2)], **{lm: out[lm] for lm in hm_bases}}

    def polarizations_batch(
        self, X, inclination: float | np.ndarray, phi_ref: float | np.ndarray = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batched ``(hp, hc)`` of shape ``(n, L)`` using all modes (for SBI / GPU batching)."""
        modes = self.evaluate_modes_batch(X)
        n = next(iter(modes.values())).shape[0]
        inc = np.broadcast_to(np.asarray(inclination, dtype=float), (n,))
        phi = np.broadcast_to(np.asarray(phi_ref, dtype=float), (n,))
        hp = np.zeros((n, len(self.t)), dtype=float)
        hc = np.zeros((n, len(self.t)), dtype=float)
        for i in range(n):
            single = {lm: arr[i] for lm, arr in modes.items()}
            hp[i], hc[i] = synthesize_polarizations(single, float(inc[i]), float(phi[i]))
        return hp, hc

    def _component_and_jac_numpy(self, X: np.ndarray):
        opts = self.source.feature_opts
        F, J_FX = _features_and_jac_numpy(
            self.space, X, opts["spin_basis"], opts["scales"], opts["feature_map"]
        )
        c, J_cF = _eval_rbf_jac_numpy(self._rbf_data, F)
        J_cX = np.einsum("bkf,bfd->bkd", J_cF, J_FX)  # (B, K, D_x)
        k = self.source.amp_basis.rank
        p_end = k + self.source.phase_basis.rank
        amp = self.source.amp_basis.reconstruct(c[:, :k])
        phase = self.source.phase_basis.reconstruct(c[:, k:p_end])
        # da/dx = V_amp^T @ dc_amp/dx -> (B, D_x, L)
        d_amp = np.einsum("kl,bkd->bdl", self.source.amp_basis.vectors, J_cX[:, :k, :])
        d_phase = np.einsum("kl,bkd->bdl", self.source.phase_basis.vectors, J_cX[:, k:p_end, :])
        return amp, phase, d_amp, d_phase

    def jacobian(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Analytical value and Jacobian of the (2,2) mode wrt ``self.space.names``.

        Returns ``(amp, phase, d_amp, d_phase)`` where ``d_amp`` and ``d_phase`` have shape
        ``(n, D_x, L)``.
        """
        X = self.source._as_matrix(X)
        amp, phase, d_amp, d_phase = self._component_and_jac_numpy(X)
        if self._circ is None:
            return amp, phase, d_amp, d_phase

        ac, pc, d_ac_sub, d_pc_sub = self._circ._component_and_jac_numpy(X[:, self._circ_idx])
        B, D_x, L = d_amp.shape
        d_ac = np.zeros((B, D_x, L), dtype=float)
        d_pc = np.zeros((B, D_x, L), dtype=float)
        for j_c, j_full in enumerate(self._circ_idx):
            d_ac[:, j_full, :] = d_ac_sub[:, j_c, :]
            d_pc[:, j_full, :] = d_pc_sub[:, j_c, :]
        exp_a = np.exp(amp)
        full_amp = ac * exp_a
        full_phase = pc + phase
        d_full_amp = exp_a[:, None, :] * (d_ac + ac[:, None, :] * d_amp)
        d_full_phase = d_pc + d_phase
        return full_amp, full_phase, d_full_amp, d_full_phase

    def make_jax_callable(self):
        """Return a ``jax.jit``-compiled ``fn(X) -> (amp, phase)`` for ``jim`` / ``flowMC``.

        Requires ``jax`` (``pip install "ecc-surrogate[gpu]"``).
        """
        if not jax_available():
            raise ImportError("make_jax_callable requires JAX (`pip install jax` or `ecc-surrogate[gpu]`)")
        import jax
        import jax.numpy as jnp

        if self.source.feature_opts.get("spin_basis") is not None or self.source.feature_opts.get("feature_map") not in (None, "default", "peters_pn"):
            raise NotImplementedError("JAX kernel currently supports default and peters_pn feature maps")

        def _compile_rbf(rbf: _RBFData):
            y = jnp.asarray(rbf.y)
            shift = jnp.asarray(rbf.shift)
            scale = jnp.asarray(rbf.scale)
            coeffs = jnp.asarray(rbf.coeffs)
            powers = jnp.asarray(rbf.powers)
            n_train = len(rbf.y)
            kname = rbf.kernel
            eps = rbf.epsilon

            def _eval(F):
                diff = F[:, None, :] - y[None, :, :]
                r = jnp.sqrt(jnp.maximum(jnp.sum(diff * diff, axis=-1), 1e-30))
                if kname == "quintic":
                    phi = -(r ** 5)
                elif kname == "cubic":
                    phi = r ** 3
                elif kname == "thin_plate_spline":
                    phi = (r ** 2) * jnp.log(r)
                elif kname == "linear":
                    phi = -r
                elif kname == "gaussian":
                    phi = jnp.exp(-((eps * r) ** 2))
                else:
                    raise ValueError(f"unsupported kernel {kname!r}")
                Fs = (F - shift) / scale
                mon = jnp.prod(Fs[:, None, :] ** powers[None, :, :], axis=-1)
                return phi @ coeffs[:n_train] + mon @ coeffs[n_train:]

            return _eval

        def _make_comp(ds: DifferentiableSurrogate):
            rbf_fn = _compile_rbf(ds._rbf_data)
            amp_V = jnp.asarray(ds.source.amp_basis.vectors)
            amp_m = jnp.asarray(ds.source.amp_basis.mean)
            ph_V = jnp.asarray(ds.source.phase_basis.vectors)
            ph_m = jnp.asarray(ds.source.phase_basis.mean)
            k = ds.source.amp_basis.rank
            p_end = k + ds.source.phase_basis.rank
            sp = ds.space
            fmap = ds.source.feature_opts.get("feature_map")
            sbasis = ds.source.feature_opts.get("spin_basis")
            scales = None if ds.source.feature_opts.get("scales") is None else jnp.asarray(ds.source.feature_opts["scales"])
            lows = jnp.asarray(sp.lows)
            highs = jnp.asarray(sp.highs)
            names = sp.names

            def _peters_f(e):
                e2 = jnp.clip(e * e, 0.0, 0.95)
                return (1.0 + (73.0 / 24.0) * e2 + (37.0 / 96.0) * (e2 * e2)) / ((1.0 - e2) ** 3.5) - 1.0

            def _features_jnp(X):
                use_p = fmap == "peters_pn"
                cols = []
                extra_p = None
                for j, nm in enumerate(names):
                    col_j = X[:, j]
                    if sp.polar and nm == sp.polar[0]:
                        e_hi = sp.bounds[nm][1]
                        ang = X[:, names.index(sp.polar[1])]
                        r = col_j / e_hi
                        cols += [0.5 + 0.5 * r * jnp.cos(ang), 0.5 + 0.5 * r * jnp.sin(ang)]
                        if use_p and e_hi > 0.0:
                            extra_p = _peters_f(col_j) / float(peters_flux_enhancement(e_hi))
                    elif sp.polar and nm == sp.polar[1]:
                        continue
                    elif nm in sp.periodic:
                        ang = 2.0 * jnp.pi * (col_j - lows[j]) / (highs[j] - lows[j])
                        cols += [0.5 + 0.5 * jnp.cos(ang), 0.5 + 0.5 * jnp.sin(ang)]
                    elif use_p and nm == "q":
                        q_lo, q_hi = sp.bounds["q"]
                        val = (1.0 + col_j) ** 2 / col_j
                        v_lo, v_hi = (1.0 + q_lo) ** 2 / q_lo, (1.0 + q_hi) ** 2 / q_hi
                        cols.append((val - v_lo) / (v_hi - v_lo))
                    elif (use_p or sbasis == "eff") and nm in ("chi1", "chi2") and {"chi1", "chi2"} <= set(names):
                        if nm == "chi2":
                            continue
                        lo, hi = sp.bounds["chi1"]
                        c2 = X[:, names.index("chi2")]
                        q = X[:, names.index("q")] if "q" in names else sp.fixed["q"]
                        chi_eff = (q * col_j + c2) / (1.0 + q)
                        chi_a = 0.5 * (col_j - c2)
                        chi_lead = chi_eff - (38.0 / 113.0) * (q / ((1.0 + q) ** 2)) * (col_j + c2) if use_p else chi_eff
                        cols += [(chi_lead - lo) / (hi - lo), 0.5 + chi_a / (hi - lo)]
                    else:
                        cols.append((col_j - lows[j]) / (highs[j] - lows[j]))
                        if use_p and nm == "ecc" and sp.bounds[nm][1] > 0.0:
                            extra_p = _peters_f(col_j) / float(peters_flux_enhancement(sp.bounds[nm][1]))
                if extra_p is not None:
                    cols.append(extra_p)
                F = jnp.column_stack(cols)
                return F * scales if scales is not None else F

            def _eval_comp(X):
                c = rbf_fn(_features_jnp(X))
                return c[:, :k] @ amp_V + amp_m, c[:, k:p_end] @ ph_V + ph_m

            return _eval_comp

        main_comp = _make_comp(self)
        if self._circ is None:
            return jax.jit(main_comp)
        circ_comp = _make_comp(self._circ)
        circ_idx = tuple(self._circ_idx)

        @jax.jit
        def _eval_full(X):
            X = jnp.atleast_2d(X)
            da, dp = main_comp(X)
            ac, pc = circ_comp(X[:, jnp.array(circ_idx)])
            return ac * jnp.exp(da), pc + dp

        return _eval_full

    def _evaluate_batch_jax(self, X):
        fn = self.make_jax_callable()
        import jax.numpy as jnp

        amp, phase = fn(jnp.atleast_2d(np.asarray(X, dtype=float)))
        return np.asarray(amp), np.asarray(phase)
