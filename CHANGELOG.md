# Changelog

## 1.0.1 (2026-12-01): correctness release

**Fix: the analysis window suppressed the merger.**
- `_make_grid`, used by the Fisher matrix, the Cutler–Vallisneri bias and the
  relative-binning PE, applied a symmetric 4% Tukey taper. On the -4000 M to +50 M window its
  end ramp spans the last ~80 M, so the (2,2) peak was multiplied by 0.68 and the ringdown by
  < 0.5.
- The new `analysis_window` tapers the first 4% of the inspiral and only the last 10 M.
- All affected results were regenerated on CI (runs `46696581237`, `46696592278`). The models
  are unchanged: accuracy, adaptive, SXS and neural numbers reproduce bit-for-bit.

Corrected numbers:
- Circular-template `chi_eff` bias (linear CV, A+, 60 Msun): `-0.282 -> -0.081` at
  `e = 0.05`. The 1-sigma crossing moved from `e ~ 0.042 / 0.017` to `~0.093 / 0.034`
  (SNR 20 / 50), close to the 3-sigma eccentricity threshold, not well before it. This is a
  linear estimate at the edge of its validity and is labelled as such.
- `sigma(chi_eff)` at the fiducial point roughly halves, because the merger now contributes.
  `e_min(20 Hz)` changes by -20% to +60%. For aLIGO at >= 100 Msun, `3 sigma_e` now
  exceeds the model's `e_max` and is flagged (`FisherResult.e_min_within_model`).
- 8000 M vs 4000 M: the gain is 1.2x–1.4x in CE / ET-D and small or none in aLIGO (was
  1.35x–2.41x everywhere). The best is ET-D at 160 Msun: `e_min(20 Hz) = 0.022`.
- Higher modes: `sigma(chi_eff)` improves 3.3x (was 3.45x) and `sigma_e` 4% (was 6%).
- PE demo: `e_ref = 0.065 ± 0.028` (truth 0.060), `chi_eff = -0.339 ± 0.037`.

**Fix: the Bilby plugin now follows Bilby's conventions and is tested against real Bilby.**
- Same taper bug.
- TD model wraps the inspiral cyclically instead of dropping it.
- FD model is the exact FFT on Bilby's grid, with no interpolation in frequency.
- Implements the relative-binning `fiducial` / `frequency_bin_edges` protocol, which v1.0.0
  claimed but did not implement.
- Rejects spins for non-spinning models.
- New `tests/test_bilby_plugin.py` and a `bilby` CI job: zero-noise H1/L1 injection,
  `log L_ratio = SNR^2/2` at the truth, TD = FD to 1e-10, relative binning = full likelihood to
  0.1. The `pe` extra is now `bilby[gw]`.

**Docs.**
- `METHOD.md` §8 states the measurability conventions: what `e_min` means, the Rayleigh
  factor, the window limitation, and the validity of the linear bias estimate. It also records
  that the PSD tables were checked against Bilby's curves.
- The SXS section now says TEOB's initial data are fitted to NR.
- README, results tables, figures and the interactive report were regenerated from the new
  JSON, and the report shows "> e_max" outside the model.

## 1.0.0 (2026-12-01)

- **DEIM/EIM empirical time nodes (`EmpiricalInterpolant` in `eccsur.reduced_basis`,
  `Surrogate.empirical_nodes`).** Greedy empirical time-node selection and exact basis
  reconstruction (`B = V[:, nodes]^{-1} V`).
- **Drop-in Bilby plugin (`eccsur.bilby_plugin`).** Time-domain and frequency-domain source
  models (`eccsur_time_domain_source_model`, `eccsur_frequency_domain_source_model`,
  `make_bilby_waveform_generator`) with exact physical `G M / (c^2 D_L)` scaling, component
  swap symmetry, Fourier merger-peak epoch alignment, and clean `None` return out-of-box.
- **Long-window (`-8000 M`) 3G measurability benchmark (`benchmarks/run_long_window_3g.py`).**
  Real `TEOBResumS-Dalí` 3-D surrogate over `[-8000, +50] M` reaches `6.6e-7` median white
  mismatch (`0.19 ms`, **4,426x** faster than TEOB) and improves 3-sigma `e_min(20 Hz)` by
  `1.35x–2.41x` across aLIGO, LIGO A+, CE, and ET-D (reaching `e_min = 0.019` at `SNR=20`,
  `~0.0037` at `SNR=100` in ET-D).
- **Public SXS Numerical Relativity three-way systematics (`benchmarks/compare_sxs_nr.py`).**
  Benchmarked against 6 public eccentric SXS NR simulations (`1355, 1356, 1364, 1365, 1371, 0089`):
  median white `Surrogate vs TEOB = 3.0e-5` vs `TEOB vs SXS NR = 5.7e-4` (20–375x subdominant).
- **Learned neural & FNO surrogate comparison (`eccsur.neural`, `benchmarks/compare_neural_vs_rbf.py`).**
  Controlled 5-D `TEOBResumS-Dalí` benchmark comparing `SVD + Quintic RBF` (`7.8e-5` white
  median), `Direct FNO-1D` (`2.9e-3`), `Random Fourier` (`3.1e-3`), and `SVD + ResMLP` (`1.3e-1`).
- **Interactive offline report (`docs/index.html`) & updated Colab notebook.**

## 0.4.0 (2026-12-01)

- **Multi-mode aligned-spin eccentric surrogate (`eccsur.modes`).** Adds co-orbital-frame
  interpolation (`h^{co}_{lm} = h_{lm} exp(+i (m/2) phi_22)`) for arbitrary higher modes
  (benchmarked on `(2,2), (2,1), (3,3), (4,4)` in 5-D aligned-spin TEOBResumS-Dalí), stacked
  into one shared-kernel RBF evaluation (`1.7–2.0 ms` single call for all 4 modes). Includes
  Wigner-d spin-weighted spherical harmonics `${}_{-2}Y_{\ell m}` and polarization synthesis
  verified to `< 1e-12` against TEOBResumS `compute_hpc`, plus per-mode and inclined
  polarization (`60°`, `90°`) validation metrics.
- **LOO-guided adaptive enrichment (`eccsur.adaptive`, `eccsur refine`).** Uses exact Rippa
  LOO residuals with kriging-believer batch selection, empirical `e_ref -> e0` inversion,
  and node-crowding protection. On 5-D 4-mode TEOBResumS-Dalí (`N ~ 2100`), two rounds cut
  worst-case mismatch by 2.3x–3.6x on `(2,2)` and 4-mode polarizations and 7.4x on `(2,1)`
  vs uniform Sobol at equal budget.
- **Residual eccentricity measurability & Cutler–Vallisneri spin bias (`eccsur.measurability`,
  `eccsur measurability`).** Fixed-grid Fisher matrix in smooth Cartesian `(e_x, e_y)`
  coordinates across official `aLIGO`, `LIGO A+ / LIGO-India`, `CE 40 km`, and `ET-D` PSDs;
  reference-frequency eccentricity mapping (`measure_at_frequency`, `evolve_ecc_peters`);
  higher-mode degeneracy-breaking analysis (`3.45x` tighter `sigma(chi_eff)` at `85°`); and
  Cutler–Vallisneri circular-template spin bias showing `|Delta chi_eff| > 1 sigma` at
  `e_ref ~ 0.017` (`SNR = 50`) and `0.042` (`SNR = 20`) in `LIGO A+`.
- **Relative-binning likelihood & Bayesian PE (`eccsur.likelihood`, `eccsur pe-demo`).**
  Exact and sparse-DFT relative-binning likelihoods (`77` bins, `< 0.1%` log-likelihood
  difference) with pure-NumPy affine-invariant ensemble MCMC. Zero-inverse-crime recovery of
  a held-out TEOBResumS-Dalí signal (`e_ref = 0.0603`, `SNR = 25`, `LIGO A+`) recovers
  `e_ref = 0.0588 ± 0.0264` in `16.9 s` on CPU.

## 0.3.0 (2026-12-01)

- **Aligned spins.** Interpolating in (chi_eff, chi_a) (`--spin-basis eff`) with per-parameter
  length scales tuned by exact leave-one-out error (`--tune-scales`, Rippa's formula for the
  augmented polyharmonic system) lowers the 5-D TEOBResumS-Dalí median mismatch from 1.7e-4
  to 1.2e-5 and the maximum from 1.8e-2 to 2.6e-3 at 3524 waveforms. The ablation shows that
  both parts are needed.
- Optional quasi-circular twin decomposition (`--decomposition circ_residual`). The twins
  are stored with every reference-mode set at no extra cost and thinned (farthest-point,
  minimum separation 0.02) so the low-dimensional system stays well conditioned. It gave no
  measurable gain in the benchmarks; it is kept as an option.
- Benchmark workflow inputs for experiments, variants and sizes. The summary plot shows the
  median and the worst case side by side, with one colour family per experiment.

## 0.2.0 (2026-12-01)

- **Reference-time labels.** `--reference-time` labels each waveform by the eccentricity and
  mean anomaly measured at the start of the window (standardised definition), not by the
  generator inputs at the starting frequency. Interpolation uses polar
  (e cos l, e sin l) features. On the toy model this lowers the median mismatch by about
  500 times at fixed training size.
- New `eccsur.eccentricity` module (`measure_eccentricity`), following Shaikh et al. 2023,
  with frequency and residual-frequency extrema. Labels with e_omega22 < 0 are rejected.
- Quintic RBF kernel is the default.
- `validate` accepts several total masses (`--total-mass 60 120`). Model timing now covers
  only the model call.
- Benchmarks: convergence studies on TEOBResumS-Dalí (f0 labels, reference labels, aligned
  spins) and a cross-check against `gw_eccentricity`, both run by a manual workflow.
- CI: newer action versions; the TEOB smoke run uses reference labels.
- First TEOBResumS-Dalí benchmark (non-spinning, q 1 to 3, e up to 0.2, free anomaly, 441
  waveforms): median white mismatch 4.1e-6, maximum 5.8e-4. Aligned spins (5-D) reach only
  8.5e-4 median at about 1800 waveforms, which is still open. Results are in `docs/results/`.

## 0.1.0 (2026-12-01)

- First prototype: TEOBResumS-Dalí and toy generators, SVD + RBF surrogate, white and aLIGO
  mismatches, CLI, tests, Colab notebook, CI job that builds TEOBResumS from the Dali tag.
