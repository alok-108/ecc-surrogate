"""Learned surrogate models for apples-to-apples comparison against polyharmonic RBF.

Provides three learned baselines sharing the same ``evaluate(X)`` / ``__call__(**params)``
interface as :class:`~eccsur.surrogate.Surrogate`, so :func:`~eccsur.validate.validate`
evaluates all models with identical mismatch and timing metrics:

- :class:`RandomFourierSurrogate`: pure NumPy/SciPy Random Fourier Features + ridge regression
  on SVD coefficients (zero external ML dependencies; always available).
- :class:`NeuralSurrogate`: PyTorch Fourier-encoded Residual MLP predicting the exact same
  (2,2) amplitude/phase SVD coefficients from ``(q, chi_eff, chi_a, e cos l, e sin l)``.
- :class:`FNOSurrogate`: PyTorch 1-D Fourier Neural Operator (spectral convolution layers over
  time) mapping parameters directly to ``(amp(t), phase(t))`` without an intermediate SVD basis.

PyTorch models require the optional dependency ``pip install ecc-surrogate[ml]``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .dataset import WaveformSet
from .generators import Waveform
from .reduced_basis import SVDBasis
from .sampling import ParamSpace


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _as_matrix(space: ParamSpace, X) -> np.ndarray:
    if isinstance(X, dict):
        X = [X]
    if isinstance(X, (list, tuple)) and X and isinstance(X[0], dict):
        X = [[d[name] for name in space.names] for d in X]
    return np.atleast_2d(np.asarray(X, dtype=float))


class _LearnedSurrogateBase:
    """Shared evaluation/validation interface matching :class:`~eccsur.surrogate.Surrogate`."""

    space: ParamSpace
    t: np.ndarray
    amp_basis: SVDBasis
    phase_basis: SVDBasis
    meta: dict
    rbf_options: dict
    feature_opts: dict
    decomposition: str = "learned"

    @property
    def modes(self) -> tuple[tuple[int, int], ...]:
        return ((2, 2),)

    def _eval_all(self, X: np.ndarray):
        a, p = self.evaluate(X)
        return a, p, None

    def __call__(self, **params) -> Waveform:
        missing = [n for n in self.space.names if n not in params]
        if missing:
            raise TypeError(f"missing parameters: {missing}")
        amp, phase = self.evaluate([params])
        return Waveform(self.t, amp[0], phase[0], 0.0, {**self.space.fixed, **params})


class RandomFourierSurrogate(_LearnedSurrogateBase):
    """Pure-NumPy Random Fourier Features + L2-regularised linear readout on SVD coefficients."""

    def __init__(
        self,
        space: ParamSpace,
        t: np.ndarray,
        amp_basis: SVDBasis,
        phase_basis: SVDBasis,
        W: np.ndarray,
        b: np.ndarray,
        weights: np.ndarray,
        *,
        spin_basis: str | None = None,
        meta: dict | None = None,
    ):
        self.space = space
        self.t = np.asarray(t, dtype=float)
        self.amp_basis = amp_basis
        self.phase_basis = phase_basis
        self._W = W
        self._b = b
        self._weights = weights
        self.feature_opts = {"spin_basis": spin_basis, "scales": None}
        self.rbf_options = {"model": "random_fourier_features", "n_features": int(len(b))}
        self.meta = dict(meta or {})

    def _phi(self, X: np.ndarray) -> np.ndarray:
        F = self.space.features(X, spin_basis=self.feature_opts["spin_basis"])
        Z = np.sqrt(2.0 / len(self._b)) * np.cos(F @ self._W + self._b)
        return np.hstack([Z, np.ones((len(F), 1), dtype=float)])

    @classmethod
    def fit(
        cls,
        train: WaveformSet,
        *,
        n_features: int = 512,
        gamma: float = 2.0,
        reg: float = 1e-6,
        amp_rtol: float = 1e-4,
        phase_rtol: float = 1e-6,
        spin_basis: str | None = None,
        seed: int = 0,
    ) -> "RandomFourierSurrogate":
        t0 = time.perf_counter()
        amp_b = SVDBasis.fit(train.amp, amp_rtol)
        ph_b = SVDBasis.fit(train.phase, phase_rtol)
        Y = np.hstack([amp_b.project(train.amp), ph_b.project(train.phase)])
        F = train.space.features(train.params, spin_basis=spin_basis)

        rng = np.random.default_rng(seed)
        W = rng.normal(scale=np.sqrt(2.0 * gamma), size=(F.shape[1], n_features))
        b = rng.uniform(0.0, 2.0 * np.pi, size=n_features)
        Z = np.hstack([np.sqrt(2.0 / n_features) * np.cos(F @ W + b), np.ones((len(F), 1))])
        A = Z.T @ Z + reg * np.eye(Z.shape[1])
        A[-1, -1] -= reg  # do not penalise bias
        weights = np.linalg.solve(A, Z.T @ Y)
        meta = {
            "n_train": len(train),
            "train_seconds": float(time.perf_counter() - t0),
            "n_params": int(weights.size + W.size + b.size),
        }
        return cls(train.space, train.t, amp_b, ph_b, W, b, weights, spin_basis=spin_basis, meta=meta)

    def evaluate(self, X) -> tuple[np.ndarray, np.ndarray]:
        X = _as_matrix(self.space, X)
        if not np.all(self.space.contains(X)):
            raise ValueError("parameter point outside the training box; the surrogate does not extrapolate")
        C = self._phi(X) @ self._weights
        k = self.amp_basis.rank
        return self.amp_basis.reconstruct(C[:, :k]), self.phase_basis.reconstruct(C[:, k:])


def _require_torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise ImportError("PyTorch surrogates require `pip install torch` (or `ecc-surrogate[ml]`)") from exc
    return torch, nn


class NeuralSurrogate(_LearnedSurrogateBase):
    """PyTorch Fourier-encoded Residual MLP predicting SVD amplitude and phase coefficients."""

    def __init__(
        self,
        space: ParamSpace,
        t: np.ndarray,
        amp_basis: SVDBasis,
        phase_basis: SVDBasis,
        model,
        y_mean: np.ndarray,
        y_std: np.ndarray,
        *,
        spin_basis: str | None = None,
        meta: dict | None = None,
    ):
        self.space = space
        self.t = np.asarray(t, dtype=float)
        self.amp_basis = amp_basis
        self.phase_basis = phase_basis
        self._model = model
        self._y_mean = np.asarray(y_mean, dtype=float)
        self._y_std = np.asarray(y_std, dtype=float)
        self.feature_opts = {"spin_basis": spin_basis, "scales": None}
        self.rbf_options = {"model": "pytorch_resmlp"}
        self.meta = dict(meta or {})

    @classmethod
    def fit(
        cls,
        train: WaveformSet,
        *,
        hidden_dim: int = 256,
        n_blocks: int = 4,
        n_fourier: int = 32,
        epochs: int = 600,
        batch_size: int = 128,
        lr: float = 2e-3,
        weight_decay: float = 1e-5,
        amp_rtol: float = 1e-4,
        phase_rtol: float = 1e-6,
        spin_basis: str | None = None,
        seed: int = 0,
    ) -> "NeuralSurrogate":
        torch, nn = _require_torch()
        torch.manual_seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()

        amp_b = SVDBasis.fit(train.amp, amp_rtol)
        ph_b = SVDBasis.fit(train.phase, phase_rtol)
        Y = np.hstack([amp_b.project(train.amp), ph_b.project(train.phase)])
        y_mean = Y.mean(axis=0)
        y_std = np.where(Y.std(axis=0) > 1e-12, Y.std(axis=0), 1.0)
        Y_norm = (Y - y_mean) / y_std

        # Variance-proportional weights matching waveform L2 error importance.
        amp_w = 1.0 / max(float(np.mean(train.amp**2)), 1e-12)
        raw_w = np.concatenate([
            np.full(amp_b.rank, amp_w) * (y_std[: amp_b.rank] ** 2),
            np.ones(ph_b.rank) * (y_std[amp_b.rank :] ** 2),
        ])
        raw_w = raw_w / np.mean(raw_w)

        F = train.space.features(train.params, spin_basis=spin_basis)
        in_dim = F.shape[1]
        out_dim = Y.shape[1]

        class _ResBlock(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.net = nn.Sequential(
                    nn.LayerNorm(d),
                    nn.GELU(),
                    nn.Linear(d, d),
                    nn.LayerNorm(d),
                    nn.GELU(),
                    nn.Linear(d, d),
                )

            def forward(self, x):
                return x + self.net(x)

        class _ResMLP(nn.Module):
            def __init__(self):
                super().__init__()
                rng = np.random.default_rng(seed)
                B = torch.tensor(rng.normal(scale=2.0, size=(in_dim, n_fourier)), dtype=torch.float32)
                self.register_buffer("B", B)
                enc_dim = in_dim + 2 * n_fourier
                self.stem = nn.Linear(enc_dim, hidden_dim)
                self.blocks = nn.ModuleList([_ResBlock(hidden_dim) for _ in range(n_blocks)])
                self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim))

            def forward(self, x):
                proj = 2.0 * np.pi * (x @ self.B)
                h = torch.cat([x, torch.sin(proj), torch.cos(proj)], dim=-1)
                h = self.stem(h)
                for blk in self.blocks:
                    h = blk(h)
                return self.head(h)

        model = _ResMLP()
        X_t = torch.tensor(F, dtype=torch.float32)
        Y_t = torch.tensor(Y_norm, dtype=torch.float32)
        W_t = torch.tensor(raw_w, dtype=torch.float32)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n = len(X_t)
        bs = min(batch_size, n)

        model.train()
        final_loss = float("nan")
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                pred = model(X_t[idx])
                loss = torch.mean(((pred - Y_t[idx]) ** 2) * W_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                final_loss = float(loss.item())
            sched.step()
        model.eval()

        n_params = sum(p.numel() for p in model.parameters())
        meta = {
            "n_train": len(train),
            "train_seconds": float(time.perf_counter() - t0),
            "n_params": int(n_params),
            "epochs": int(epochs),
            "final_loss": final_loss,
        }
        return cls(train.space, train.t, amp_b, ph_b, model, y_mean, y_std,
                   spin_basis=spin_basis, meta=meta)

    def evaluate(self, X) -> tuple[np.ndarray, np.ndarray]:
        torch, _ = _require_torch()
        X = _as_matrix(self.space, X)
        if not np.all(self.space.contains(X)):
            raise ValueError("parameter point outside the training box; the surrogate does not extrapolate")
        F = self.space.features(X, spin_basis=self.feature_opts["spin_basis"])
        with torch.no_grad():
            pred = self._model(torch.tensor(F, dtype=torch.float32)).numpy()
        C = pred * self._y_std + self._y_mean
        k = self.amp_basis.rank
        return self.amp_basis.reconstruct(C[:, :k]), self.phase_basis.reconstruct(C[:, k:])


class FNOSurrogate(_LearnedSurrogateBase):
    """PyTorch 1-D Fourier Neural Operator mapping parameters directly to ``(amp(t), phase(t))``.

    Evaluates spectral 1-D convolutions (Li et al. 2021) over a strided/full time grid and
    smoothly cubic-interpolates to ``train.t`` if downsampled for fast CPU training.
    """

    def __init__(
        self,
        space: ParamSpace,
        t: np.ndarray,
        t_fno: np.ndarray,
        model,
        amp_mean: np.ndarray,
        amp_scale: float,
        phase_mean: np.ndarray,
        phase_scale: float,
        *,
        spin_basis: str | None = None,
        meta: dict | None = None,
    ):
        self.space = space
        self.t = np.asarray(t, dtype=float)
        self._t_fno = np.asarray(t_fno, dtype=float)
        self._model = model
        self._amp_mean = np.asarray(amp_mean, dtype=float)
        self._amp_scale = float(amp_scale)
        self._phase_mean = np.asarray(phase_mean, dtype=float)
        self._phase_scale = float(phase_scale)
        # Dummy rank-0 bases purely for validate() reporting compatibility.
        self.amp_basis = SVDBasis(np.zeros_like(self.t), np.zeros((1, len(self.t))), np.zeros(1))
        self.phase_basis = SVDBasis(np.zeros_like(self.t), np.zeros((1, len(self.t))), np.zeros(1))
        self.feature_opts = {"spin_basis": spin_basis, "scales": None}
        self.rbf_options = {"model": "pytorch_fno1d"}
        self.meta = dict(meta or {})

    @classmethod
    def fit(
        cls,
        train: WaveformSet,
        *,
        n_grid: int = 256,
        modes: int = 48,
        width: int = 48,
        n_layers: int = 3,
        epochs: int = 200,
        batch_size: int = 64,
        lr: float = 3e-3,
        spin_basis: str | None = None,
        seed: int = 0,
    ) -> "FNOSurrogate":
        from scipy.interpolate import CubicSpline

        torch, nn = _require_torch()
        torch.manual_seed(seed)
        np.random.seed(seed)
        t0 = time.perf_counter()

        # Resample training (amp, phase) residuals onto a compact uniform FNO grid of size n_grid.
        t_fno = np.linspace(train.t[0], train.t[-1], min(n_grid, len(train.t)))
        amp_g = np.array([CubicSpline(train.t, a)(t_fno) for a in train.amp], dtype=float)
        ph_g = np.array([CubicSpline(train.t, p)(t_fno) for p in train.phase], dtype=float)

        amp_mean = amp_g.mean(axis=0)
        ph_mean = ph_g.mean(axis=0)
        amp_scale = float(np.std(amp_g - amp_mean)) or 1.0
        ph_scale = float(np.std(ph_g - ph_mean)) or 1.0
        Y = np.stack([(amp_g - amp_mean) / amp_scale, (ph_g - ph_mean) / ph_scale], axis=-1)  # (N, L, 2)

        F = train.space.features(train.params, spin_basis=spin_basis)
        in_dim = F.shape[1]
        L = len(t_fno)
        t_coord = np.linspace(-1.0, 1.0, L, dtype=np.float32)

        class _SpectralConv1d(nn.Module):
            def __init__(self, ch: int, k_modes: int):
                super().__init__()
                self.k_modes = min(k_modes, L // 2 + 1)
                scale = 1.0 / (ch * ch)
                self.w_re = nn.Parameter(scale * torch.randn(ch, ch, self.k_modes))
                self.w_im = nn.Parameter(scale * torch.randn(ch, ch, self.k_modes))

            def forward(self, x):
                # x: (B, C, L)
                xf = torch.fft.rfft(x, dim=-1)
                out_f = torch.zeros_like(xf)
                w = torch.complex(self.w_re, self.w_im)
                out_f[:, :, : self.k_modes] = torch.einsum("bck,cdk->bdk", xf[:, :, : self.k_modes], w)
                return torch.fft.irfft(out_f, n=x.shape[-1], dim=-1)

        class _FNO1d(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("t_coord", torch.tensor(t_coord).view(1, 1, L))
                self.lift = nn.Conv1d(in_dim + 1, width, kernel_size=1)
                self.convs = nn.ModuleList([_SpectralConv1d(width, modes) for _ in range(n_layers)])
                self.ws = nn.ModuleList([nn.Conv1d(width, width, kernel_size=1) for _ in range(n_layers)])
                self.proj = nn.Sequential(
                    nn.Conv1d(width, width, kernel_size=1),
                    nn.GELU(),
                    nn.Conv1d(width, 2, kernel_size=1),
                )

            def forward(self, p):
                # p: (B, D) -> broadcast along time axis and concatenate coordinate t_coord
                B = p.shape[0]
                pt = p.unsqueeze(-1).expand(B, in_dim, L)
                tc = self.t_coord.expand(B, 1, L)
                x = self.lift(torch.cat([pt, tc], dim=1))
                for conv, w in zip(self.convs, self.ws):
                    x = torch.nn.functional.gelu(conv(x) + w(x))
                return self.proj(x).transpose(1, 2)  # (B, L, 2)

        model = _FNO1d()
        X_t = torch.tensor(F, dtype=torch.float32)
        Y_t = torch.tensor(Y, dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n = len(X_t)
        bs = min(batch_size, n)

        model.train()
        final_loss = float("nan")
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                pred = model(X_t[idx])
                loss = torch.mean((pred - Y_t[idx]) ** 2)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                final_loss = float(loss.item())
            sched.step()
        model.eval()

        n_params = sum(p.numel() for p in model.parameters())
        meta = {
            "n_train": len(train),
            "train_seconds": float(time.perf_counter() - t0),
            "n_params": int(n_params),
            "n_grid": int(L),
            "modes": int(modes),
            "epochs": int(epochs),
            "final_loss": final_loss,
        }
        return cls(train.space, train.t, t_fno, model, amp_mean, amp_scale, ph_mean, ph_scale,
                   spin_basis=spin_basis, meta=meta)

    def evaluate(self, X) -> tuple[np.ndarray, np.ndarray]:
        from scipy.interpolate import CubicSpline

        torch, _ = _require_torch()
        X = _as_matrix(self.space, X)
        if not np.all(self.space.contains(X)):
            raise ValueError("parameter point outside the training box; the surrogate does not extrapolate")
        F = self.space.features(X, spin_basis=self.feature_opts["spin_basis"])
        with torch.no_grad():
            pred = self._model(torch.tensor(F, dtype=torch.float32)).numpy()  # (n, L_fno, 2)
        amp_g = pred[:, :, 0] * self._amp_scale + self._amp_mean
        ph_g = pred[:, :, 1] * self._phase_scale + self._phase_mean
        if len(self._t_fno) == len(self.t) and np.allclose(self._t_fno, self.t):
            return amp_g, ph_g
        amp = CubicSpline(self._t_fno, amp_g, axis=1)(self.t)
        ph = CubicSpline(self._t_fno, ph_g, axis=1)(self.t)
        return amp, ph
