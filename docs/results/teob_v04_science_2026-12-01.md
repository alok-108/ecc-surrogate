# TEOBResumS-Dalí v0.4.0 science benchmark (2026-12-01)

Section 1 numbers were produced on GitHub Actions CI (run `46642570007`); sections 2–4 were
regenerated in v1.0.1 (run `46696581237`, same models) against real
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

> **Corrected in v1.0.1.** Up to v1.0.0 the Fisher grid used a symmetric taper that also
> covered the merger (peak amplitude x0.68). With the merger-preserving `analysis_window` the
> numbers below were regenerated on CI (run `46696581237`); see `docs/METHOD.md` §8.

Fiducial binary: `q = 2.0`, `chi1 = 0.2`, `chi2 = -0.1`, circular null limit `e_ref = 0`
(non-singular Cartesian `(e_x, e_y)` Fisher block), single-detector face-on `(2,2)`,
marginalised over `M_tot, q, chi1, chi2, t_c, phi_ref, ln A`. Each cell is
`3 sigma_e` at `t_ref = -4000 M` / that value mapped to 20 Hz with Peters' `e ~ f^(-19/18)`.
Uncertainties scale as `1 / SNR`. † = `3 sigma_e` exceeds the model's `e_max = 0.2`: the
Fisher estimate is outside the modelled range and only says "not measurable below 0.2".

> **Window caveat:** only the modelled `4000 M` window carries information (`f_start` in the
> header). Where `f_start` is above the detector's `f_low` (small masses, and `CE` / `ET-D`
> everywhere), inspiral below `f_start` is ignored and these `e_min` are conservative upper
> bounds; see the `8000 M` study.

| Detector | M = 35 Msun (`32.1 Hz`) | M = 45 Msun (`24.9 Hz`) | M = 60 Msun (`18.7 Hz`) | M = 80 Msun (`14.0 Hz`) | M = 100 Msun (`11.2 Hz`) | M = 120 Msun (`9.4 Hz`) |
|---|---|---|---|---|---|---|
| aLIGO Design (`f_low = 20 Hz`) | 0.108 / 0.172 | 0.117 / 0.146 | 0.142 / 0.133 | 0.184 / 0.130 | 0.245 / 0.144 † | 0.337 / 0.177 † |
| LIGO A+ / LIGO-India (`10 Hz`) | 0.091 / 0.147 | 0.095 / 0.118 | 0.104 / 0.097 | 0.120 / 0.083 | 0.139 / 0.078 | 0.163 / 0.076 |
| Cosmic Explorer 40 km (`5 Hz`) | 0.092 / 0.148 | 0.091 / 0.114 | 0.090 / 0.084 | 0.088 / 0.061 | 0.087 / 0.048 | 0.088 / 0.040 |
| Einstein Telescope ET-D (`5 Hz`) | 0.089 / 0.144 | 0.095 / 0.119 | 0.100 / 0.093 | 0.095 / 0.066 | 0.096 / 0.053 | 0.098 / 0.044 |

In `LIGO A+` the eccentricity–spin correlation is `rho(e, chi_eff) = +0.41` at
`60 Msun` (`+0.14` at `120 Msun`). This is why the marginalised `3 sigma_e`
(`0.104` at `t_ref`) is larger than the unmarginalised mismatch threshold
`SNR sqrt(2 MM) = 3` (`0.074`).

### Higher-mode degeneracy breaking (`q = 2.5, e_ref = 0.04, M = 80 Msun, SNR = 20, LIGO A+`)

| Inclination `iota` | `sigma_e` (2,2) only | `sigma_e` 4 modes | `sigma(chi_eff)` (2,2) only | `sigma(chi_eff)` 4 modes |
|---:|---:|---:|---:|---:|
| 0° | 0.0343 | 0.0343 (1.00x) | 0.140 | 0.140 (1.00x) |
| 30° | 0.0343 | 0.0341 (1.00x) | 0.140 | 0.050 (2.81x) |
| 60° | 0.0343 | 0.0334 (1.03x) | 0.140 | 0.044 (3.19x) |
| 85° | 0.0343 | 0.0329 (1.04x) | 0.140 | 0.042 (3.33x) |

Adding `(2,1), (3,3), (4,4)` cuts `sigma(chi_eff)` by up to **3.33x** for edge-on
binaries and tightens `sigma_e` by 4.3%: the higher modes mostly break the
mass-ratio/spin degeneracy, and help eccentricity only indirectly.

## 3. Cutler–Vallisneri circular-template spin bias (`M = 60 Msun, q = 2.0, LIGO A+`)

Linear (first-order) estimate of the bias from fitting an eccentric signal with quasi-circular
templates. `sigma_stat(chi_eff) = 0.139` at SNR = 20:

| Injected `e_ref` | Mismatch vs circular | Systematic `Delta chi_eff` | `|Delta chi_eff| / sigma_stat` (SNR = 20) | `|Delta chi_eff| / sigma_stat` (SNR = 50) | Relative `Delta M_c / M_c` |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 5.1e-05 | -0.009 | 0.06 σ | 0.16 σ | -9.0e-04 |
| 0.010 | 2.0e-04 | -0.017 | 0.12 σ | 0.31 σ | -1.7e-03 |
| 0.020 | 8.0e-04 | -0.034 | 0.24 σ | 0.61 σ | -3.1e-03 |
| 0.030 | 1.8e-03 | -0.050 | 0.36 σ | 0.90 σ | -4.1e-03 |
| 0.050 | 5.1e-03 | -0.081 | 0.58 σ | **1.46 σ** | -5.5e-03 |
| 0.080 | 1.4e-02 | -0.124 | 0.89 σ | **2.22 σ** | -5.9e-03 |
| 0.120 | 4.0e-02 | -0.172 | **1.23 σ** | **3.09 σ** | -8.1e-03 |
| 0.160 | 9.7e-02 | -0.249 | **1.79 σ** | **4.47 σ** | -2.8e-02 |

The bias is negative: a shorter eccentric inspiral mimics negative aligned spin. It reaches
`1 sigma` at `e_ref ~ 0.093` for SNR = 20 and at `e_ref ~ 0.034` for SNR = 50 (aLIGO:
`0.148` / `0.067`).
- For comparison, the eccentricity itself is `3 sigma` measurable from `e_ref ~ 0.104`
  (SNR = 20) and `~ 0.041` (SNR = 50) at the same reference time.
- So at SNR = 50 a `1 sigma` spin bias appears slightly before eccentricity is detectable;
  at SNR = 20 the two arrive together.
- At the crossings the eccentric/circular mismatch is `2e-02` (SNR 20) and `2e-03`
  (SNR 50). That is the edge of validity of a linear estimate, so treat these as indicative
  until full PE confirms them.

![Measurability and spin bias summary](../figures/teob_v04_measurability.png)

## 4. Zero-inverse-crime relative-binning Bayesian injection-recovery

Data generated directly by **TEOBResumS-Dalí (`EOBRun_module`)** (not the surrogate) at
`M_tot = 60 Msun`, `SNR = 25` in `LIGO A+`. The 6 intrinsic parameters are recovered with the
5-D surrogate inside `RelativeBinningLikelihood` (`77` bins;
`|logL_RB - logL_exact| = 0.22` out of `309.3`), using affine-invariant
ensemble MCMC (`21.7 s` wall time, acceptance
`0.44`). Extrinsic parameters are held at their true values.

| Parameter | True TEOBResumS-Dalí | Posterior median ± 1σ (5%–95%) | Fisher 1σ |
|---|---:|---|---:|
| `e_ref` | **0.0603** | **0.0654 ± 0.0280** (`[0.0208, 0.1109]`) | 0.0306 |
| `M_tot` [Msun] | **60.00** | **59.79 ± 0.66** (`[58.66, 60.88]`) | 1.16 |
| `q` | **1.852** | **1.837 ± 0.083** (`[1.702, 1.969]`) | 0.164 |
| `chi_eff` | **-0.336** | **-0.340 ± 0.037** (`[-0.397, -0.280]`) | 0.056 |

Null quasi-circular injection directly from TEOBResumS-Dalí (`e_true = 0`, `M = 60`, `q = 2.0`,
`chi_eff = +0.100`, `SNR = 25`): recovered `e_x = -0.006 ± 0.029`,
`e_y = -0.003 ± 0.029` (consistent with zero), `e_ref` 95% upper limit
`0.075`, `chi_eff = +0.095 ± 0.035`.

![Relative-binning Bayesian PE recovery](../figures/teob_v04_pe_recovery.png)

Full JSON archives:
- [teob_v04_multimode_2026-12-01.json](teob_v04_multimode_2026-12-01.json)
- [teob_v04_adaptive_diag_2026-12-01.json](teob_v04_adaptive_diag_2026-12-01.json)
- [teob_v04_measurability_2026-12-01.json](teob_v04_measurability_2026-12-01.json)
- [teob_v04_pe_recovery_2026-12-01.json](teob_v04_pe_recovery_2026-12-01.json)
