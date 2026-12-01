# TEOBResumS-Dalí v0.4.0 science benchmark (2026-12-01)

All numbers below were produced on GitHub Actions CI (run `46642570007`) against real
**TEOBResumS-Dalí** compiled from tag `v1.1.2-Dali` (`benchmarks/run_v04_science.py`),
over a 5-D aligned-spin box:

- `q in [1, 3]`, `chi1, chi2 in [-0.5, 0.5]`, `e_ref <= 0.20`, free mean anomaly
  `l_ref in [0, 2 pi)` measured at `t_ref = -4000 M` (`t in [-4000, +50] M`, `dt = 1 M`, `f0 = 0.004`).
- Modes: `(2,2), (2,1), (3,3), (4,4)` in co-orbital frame (`--spin-basis eff --tune-scales`, quintic RBF).
- Held-out test set: `104` uniform waveforms inside `e_ref <= 0.20` (from 128 draws).

## 1. Multi-mode 5-D aligned-spin accuracy & LOO-guided adaptive enrichment

Single-call surrogate time for **all four modes simultaneously**: `1.7–2.0 ms` (`0.94 ms` batched),
vs `263.9 ms` for TEOBResumS-Dalí (`~135–153x` single-call speedup, `~280x` batched).

| Configuration | N train | (2,2) white med / max | (2,2) aLIGO 60 Msun med / max | (2,2) aLIGO 120 Msun med / max | (2,1) white med / max | (3,3) white med / max | (4,4) white med / max | 4-mode pol 60° (60 Msun) med / max | 4-mode pol 90° (60 Msun) med / max |
|---|---:|---|---|---|---|---|---|---|---|
| Base Sobol | 1552 | 7.1e-5 / 1.0e-2 | 6.1e-5 / 1.0e-2 | 1.5e-5 / 4.2e-3 | 7.1e-5 / 1.4e-1 | 1.0e-3 / 2.7e-2 | 1.7e-3 / 5.2e-2 | 2.1e-4 / 2.3e-2 | 2.9e-4 / 2.5e-2 |
| Uniform Sobol | 2038 | 3.3e-5 / 8.3e-3 | 2.8e-5 / 8.6e-3 | 7.2e-6 / 3.1e-3 | 5.5e-5 / 3.9e-1 | 4.8e-4 / 4.3e-2 | 8.6e-4 / 7.8e-2 | 1.0e-4 / 1.6e-2 | 1.2e-4 / 1.9e-2 |
| **LOO-Adaptive (2 rounds)** | **2137** | **3.6e-5 / 4.9e-3** | **3.5e-5 / 3.6e-3** | **9.1e-6 / 8.8e-4** | **4.7e-5 / 5.3e-2** | **5.1e-4 / 2.0e-2** | **9.6e-4 / 3.6e-2** | **1.0e-4 / 4.8e-3** | **1.4e-4 / 6.5e-3** |

At essentially equal training budget, two rounds of Rippa LOO-guided adaptive enrichment cut
the worst-case mismatch across every mode and polarization by **1.7x to 7.4x** (and p95
errors by ~2x), while leaving interior medians essentially unchanged:

- `(2,2)` aLIGO 60 Msun max: `8.6e-3 -> 3.6e-3` (2.3x better); 120 Msun max: `3.1e-3 -> 8.8e-4` (3.6x better).
- 4-mode polarization (60° inclined, 60 Msun) max: `1.6e-2 -> 4.8e-3` (3.3x better; p95 `3.7e-3 -> 2.1e-3`).
- 4-mode polarization (90° edge-on, 60 Msun) max: `1.9e-2 -> 6.5e-3` (2.9x better; p95 `5.0e-3 -> 2.8e-3`).

![Multi-mode adaptive comparison](../figures/teob_v04_multimode_adaptive.png)

## 2. Residual eccentricity measurability (Fisher matrix, SNR = 20)

Fiducial binary: `q = 2.0`, `chi1 = 0.2`, `chi2 = -0.1`, circular null limit `e_ref = 0`
(non-singular Cartesian `(e_x, e_y)` Fisher block), evaluated across 4 detector PSDs
(`aLIGO Design`, `LIGO A+ / LIGO-India`, `Cosmic Explorer 40 km`, `Einstein Telescope ET-D`).
Uncertainties scale strictly as `1 / SNR` (e.g. divide by 2.5 for `SNR = 50`, or by 5 for `SNR = 100`).

> **Window caveat:** The surrogate window is `4000 M`, starting at `f_start = 18.7 Hz` for
> `60 Msun` and `9.4 Hz` for `120 Msun`. For `M <= 45 Msun` in `aLIGO` (`f_low = 20 Hz`) and
> for `CE` / `ET-D` (`f_low = 5 Hz`), part of the low-frequency inspiral lies before `t = -4000 M`,
> so these `e_min` values are conservative upper bounds; longer inspiral windows would tighten
> `CE` and `ET-D` thresholds further.

| Detector | M = 60 Msun (`f_start = 18.7 Hz`): `e_min(3σ)` / `e_min(20 Hz)` | M = 80 Msun (`14.0 Hz`): `e_min(3σ)` / `e_min(20 Hz)` | M = 100 Msun (`11.2 Hz`): `e_min(3σ)` / `e_min(20 Hz)` | M = 120 Msun (`9.4 Hz`): `e_min(3σ)` / `e_min(20 Hz)` |
|---|---|---|---|---|
| aLIGO Design (`f_low = 20 Hz`) | 0.135 / 0.126 | 0.152 / 0.107 | 0.185 / 0.105 | 0.226 / 0.109 |
| LIGO A+ / LIGO-India (`10 Hz`) | 0.110 / 0.103 | 0.118 / 0.082 | 0.129 / 0.071 | 0.141 / 0.065 |
| Cosmic Explorer 40 km (`5 Hz`) | 0.113 / 0.106 | 0.108 / 0.075 | 0.105 / 0.058 | 0.104 / 0.048 |
| Einstein Telescope ET-D (`5 Hz`) | 0.107 / 0.100 | 0.100 / 0.069 | 0.099 / 0.054 | 0.100 / 0.045 |

In `LIGO A+`, the eccentricity–spin correlation is `rho(e, chi_eff) = +0.71` at `60 Msun`
(`+0.51` at `120 Msun`), explaining why marginalised Fisher `e_min(3σ)` (`0.110`) exceeds the
unmarginalised Lindblom/Baird mismatch threshold (`0.074`) by ~50%.

### Higher-mode degeneracy breaking (`q = 2.5, M = 80 Msun, SNR = 20, LIGO A+`)

| Inclination `iota` | `sigma_e` (2,2) only | `sigma_e` 4 modes | `sigma(chi_eff)` (2,2) only | `sigma(chi_eff)` 4 modes |
|---:|---:|---:|---:|---:|
| 0° (face-on) | 0.0314 | 0.0314 (1.00x) | 0.208 | 0.208 (1.00x) |
| 30° | 0.0314 | 0.0306 (1.03x) | 0.208 | 0.077 (2.70x) |
| 60° | 0.0314 | 0.0300 (1.05x) | 0.208 | 0.064 (3.23x) |
| 85° (edge-on) | 0.0314 | 0.0296 (1.06x) | 0.208 | 0.060 (3.45x) |

Adding `(2,1), (3,3), (4,4)` cuts `sigma(chi_eff)` by up to **3.45x** and tightens `sigma_e`
by **6.2%** at fixed SNR = 20 by breaking the `(q, chi_eff, e)` degeneracy.

## 3. Cutler–Vallisneri circular-template spin bias (`M = 60 Msun, q = 2.0, LIGO A+`)

Fitting an eccentric TEOBResumS-Dalí signal with a quasi-circular template biases recovered
effective spin **negatively** (shorter eccentric inspiral mimics negative aligned spin):

| Injected `e_ref` | Mismatch vs circular | Systematic `Delta chi_eff` | `|Delta chi_eff| / sigma_stat` (SNR = 20) | `|Delta chi_eff| / sigma_stat` (SNR = 50) | Relative `Delta M_c / M_c` |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 6.3e-5 | -0.029 | 0.12 σ | 0.30 σ | -2.0e-3 |
| 0.010 | 2.5e-4 | -0.057 | 0.24 σ | 0.61 σ | -3.9e-3 |
| 0.020 | 9.9e-4 | -0.114 | 0.48 σ | **1.21 σ** | -7.4e-3 |
| 0.030 | 2.2e-3 | -0.171 | 0.73 σ | **1.81 σ** | -1.1e-2 |
| 0.050 | 6.3e-3 | -0.282 | **1.20 σ** | **2.99 σ** | -1.6e-2 |
| 0.080 | 1.8e-2 | -0.425 | **1.80 σ** | **4.49 σ** | -2.2e-2 |

Even at `e_ref ~ 0.017` (`SNR = 50`) or `e_ref ~ 0.042` (`SNR = 20`), circular-template
recovery biases `chi_eff` beyond `1 sigma` statistical uncertainty — **before** eccentricity
crosses the `3 sigma` detection threshold (`e_min ~ 0.11` at SNR = 20).

![Measurability and spin bias summary](../figures/teob_v04_measurability.png)

## 4. Zero-inverse-crime relative-binning Bayesian injection-recovery

Data generated directly by **TEOBResumS-Dalí (`EOBRun_module`)** (not the surrogate) at
`M_tot = 60 Msun`, `SNR = 25` in `LIGO A+`; recovered using the 5-D surrogate inside
`RelativeBinningLikelihood` (`77` bins; `|logL_RB - logL_exact| = 0.24` out of `308.4` = `0.08%`)
with affine-invariant ensemble MCMC (`24` walkers, `260` steps, `90` burn-in, **`16.9 s`** wall time,
acceptance `0.45`):

| Parameter | True TEOBResumS-Dalí | Posterior median ± 1σ (5%–95%) | Fisher 1σ |
|---|---:|---|---:|
| `e_ref` | **0.0603** | **0.0588 ± 0.0264** (`[0.020, 0.108]`) | 0.0317 |
| `M_tot` [Msun] | **60.00** | **60.26 ± 0.86** (`[58.87, 61.64]`) | 1.27 |
| `q` | **1.852** | **1.860 ± 0.100** (`[1.70, 2.03]`) | 0.172 |
| `chi_eff` | **-0.336** | **-0.312 ± 0.045** (`[-0.391, -0.250]`) | 0.073 |

Null quasi-circular injection directly from TEOBResumS-Dalí (`e_true = 0.0`, `M = 60`, `q = 2.0`,
`chi_eff = +0.100`, `SNR = 25`): recovered `e_x = -0.003 ± 0.027`, `e_y = -0.003 ± 0.028`
(centered on zero), `e_ref` 95% upper limit `0.070`, `chi_eff = +0.102 ± 0.042`.

![Relative-binning Bayesian PE recovery](../figures/teob_v04_pe_recovery.png)

Full JSON archives:
- [teob_v04_multimode_2026-12-01.json](teob_v04_multimode_2026-12-01.json)
- [teob_v04_adaptive_diag_2026-12-01.json](teob_v04_adaptive_diag_2026-12-01.json)
- [teob_v04_measurability_2026-12-01.json](teob_v04_measurability_2026-12-01.json)
- [teob_v04_pe_recovery_2026-12-01.json](teob_v04_pe_recovery_2026-12-01.json)
