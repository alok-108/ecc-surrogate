# Changelog

## 3.2.1 (2026-12-15): archival DOI, 9-D drivers, and manuscript suite

- Archival **Zenodo DOI** integration via `.zenodo.json` and release webhook activation.
- Added **9-D two-spin precessing** parameter space and generator support
  (`PREC_9D_NAMES`, `precessing_space_9d`, `generate_precessing_set(..., two_spin=True)`),
  plus wide-box (`train_wide_v4.py`), 9-D (`train_precessing_9d.py`), and Slurm cluster drivers.
- Added [paper/main.tex](paper/main.tex) (APS/PRD methods manuscript),
  [paper/joss/paper.md](paper/joss/paper.md), [colab_v4_wide_and_9d.ipynb](notebooks/colab_v4_wide_and_9d.ipynb),
  and automated TeXLive PDF compilation workflow (`.github/workflows/paper.yml`).

## 3.2.0 (2026-12-08): LVK / Astrophysics ecosystem integration

No trained checkpoint weights changed; all `v3.0.0` / `v3.1.0` accuracy numbers stand.
This release upgrades the package interfaces for production gravitational-wave pipelines:

- **Physical reference frequency & early-inspiral hybridization (`eccsur.hybrid`):**
  - `e_at_tref_from_fref`: maps LVK `(eccentricity, mean_anomaly)` specified at physical
    `f_ref` (Hz) into the surrogate's `t_ref = -4000 M` coordinates.
  - `hybridize_early_inspiral`: extends finite `-4000 M` waveforms smoothly backward with
    1.5PN + Peters (1964) quadrupole inspiral (`C^1` cosine blend, exact peak preservation),
    verified on cached `seobnr-v3` at `25 Msun`, `f_low = 20 Hz` (`4,051 -> 46,680` samples).
- **Bilby & PyCBC pipeline adapters (`eccsur.bilby_plugin`, `eccsur.pycbc_plugin`):**
  - Added `reference_frequency` (Hz), `hybridize`, and out-of-box `fallback_model` hook to
    `eccsur_time_domain_source_model` and `eccsur_frequency_domain_source_model`.
  - Added 7-D precessing Bilby source models (`eccsur_precessing_time_domain_source_model`,
    `eccsur_precessing_frequency_domain_source_model`) and `make_bilby_waveform_generator`
    support for `precessing-v3`.
  - Registered `pycbc.waveform.td` and `pycbc.waveform.fd` entry points (`eccsur_seobnr`,
    `eccsur_teob`, `eccsur_teob_e040`) backed by `generate_pycbc_td_arrays` /
    `generate_pycbc_fd_arrays`.
- **Differentiable batched engine & conformal UQ (`eccsur.jax_backend`, `eccsur.uq`):**
  - `DifferentiableSurrogate`: vectorized NumPy batching matching `Surrogate.evaluate` to
    `< 1e-11`, exact analytical parameter Jacobians `d(amp, phase)/dtheta`, and optional
    `make_jax_callable()` (`jax.jit` + `vmap` + `grad` via `pip install "ecc-surrogate[gpu]"`).
  - `SurrogateUncertainty` and `HybridSurrogateEvaluator`: per-query k-NN feature distance
    + Rippa LOO conformal error gating and automatic fallback routing.
- **Academic & workflow hygiene:** added `CITATION.cff`, `examples/bilby_pipe/asimov_o4_eccentric.ini`,
  `examples/pycbc_matched_filter.py`, and `examples/jim_gpu_pe.py`.

## 3.1.0 (2026-12-07): model distribution and release quality

No model or result changed; the v3.0.0 numbers stand. This release makes the published
checkpoints usable straight from `pip install ecc-surrogate`.

**Pretrained models by name (`eccsur.models`).**
- Added a registry of the four published checkpoints: `seobnr-v3`, `teob-v2`, `teob-e040-v3` and
  `precessing-v3` (experimental). Each entry records its release URL, size, SHA-256, parameter
  domain, modes, accuracy, limitations and status.
- New ways to fetch them:
  - `eccsur.load_model(name)` and `eccsur.download_model(name)`.
  - CLI: `eccsur models` and `eccsur download-model <name>|all`.
- Downloads go to a `.part` file and are moved into place only after the size and SHA-256 match.
  A corrupt or stale cached copy is fetched again. The cache is `$ECCSUR_CACHE`, or
  `~/.cache/eccsur` (`%LOCALAPPDATA%\eccsur` on Windows).
- Registered names also work as `--model` in the CLI and in `make_bilby_waveform_generator`.
  Precessing models are refused there with a clear message.
- New [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md), generated from the registry. A test keeps the
  checksums in sync.

**Robustness.**
- `Surrogate.load` and `PrecessingSurrogate.load` raise `eccsur.CheckpointError`, naming the file,
  for:
  - truncated, corrupted or random files
  - a checkpoint of the wrong kind
  A missing file still raises `FileNotFoundError`. Loading still uses `allow_pickle=False`.
- Plotting without matplotlib now says `pip install "ecc-surrogate[plot]"` instead of raising a
  bare `ModuleNotFoundError`. The clean-install CI job found this.

**CI and packaging.**
- New `package` job: builds the wheel and sdist, installs each into a clean venv (not editable),
  and runs the test suite against the installed package.
  - Platforms: Linux, Windows and macOS on Python 3.10 and 3.12, plus the sdist on Linux.
  - It also downloads and evaluates a published checkpoint.
- The unit tests now also run on Python 3.10.
- `publish.yml` publishes to PyPI with Trusted Publishing (OIDC) whenever a GitHub release is
  published.
- Project URLs and Python-version classifiers added to the package metadata.

## 3.0.0 (2026-12-04): SEOBNRv5EHM backend, e ≤ 0.4, precessing prototype

Full report: [v30_complete_2026-12-04.md](docs/results/v30_complete_2026-12-04.md). All runs:
4-core laptop CPU (WSL2), `TEOBResumS-Dalí v1.1.2-Dali`, `pyseobnr 0.3.7`.

**SEOBNRv5EHM backend (`backend="seobnr"`, extra `pip install -e ".[eob]"`).**
- `eccsur.generators.seobnrv5ehm` returns waveforms in the TEOB conventions (`h/nu`, `h22 ~ A
  exp(-i phase)`, peak alignment) via the new `standardize_modes`. Dataset, relabelling, adaptive,
  surrogate, CLI (`eccsur generate --backend seobnr`) and Bilby (`NU_SCALED_BACKENDS`) code paths
  are shared.
- 5-D 4-mode surrogate (`q ≤ 3`, `|chi| ≤ 0.5`, `e ≤ 0.2`, `N = 2,936`, 107 held-out waveforms):
  (2,2) white `6.1e-6` median / `3.7e-4` max, aLIGO 60 Msun max `2.5e-4`, inclined 4-mode max
  `3.3e-4`, `3.4 ms` per call (`253x` faster than SEOBNRv5EHM).
- Against 18 public SXS NR simulations (Pillar 2 protocol): (2,2) median `8.2e-5` vs `6.7e-4` for
  the v2 TEOB-trained model (`8x`), and 4-mode 60° median `9.2e-5` vs `1.8e-3` (`20x`). v3 is
  closer to NR on 17 of 18. The exception is `SXS:BBH:0089` (`q = 1`, `chi1 = -0.5`, a box
  corner): `7.9e-4` vs `3.0e-4`, an emulation error of the surrogate.
- Fixed: SEOBNRv5EHM's initial `arg h22` sits on the `±π` branch cut, which flipped the sign of
  odd-`m` co-orbital modes between neighbouring training points (`~1e-1` 4-mode errors).
  `standardize_modes(..., phase0_center=π)` pins the branch; regression test added.

**Higher eccentricity (`e_gw ≤ 0.4` at `-4000 M`).**
- New `benchmarks/train_v3.py` (one driver for `teob`, `seobnr`, `toy`). A TEOB surrogate with
  `M f0 = 0.003`, `N = 3,281` gives (2,2) white `1.5e-4` median / `9.9e-3` max, aLIGO 60 Msun max
  `6.8e-3`, `4.9 ms` (`267x`). Accuracy falls with eccentricity (`[0.3, 0.4)`: median `1.6e-3`, max
  `9.9e-3`), so for `e ≤ 0.2` the v2 model remains the more accurate TEOB choice.

**Precessing eccentric prototype (`eccsur.precession`, 7-D).**
- New: vectorised Wigner-D rotations, `<L_(a L_b)>` radiation axis, minimal-rotation frame, and a
  canonical source frame at `t_ref` (as in NRSur7dq4). Also `teob_precessing_inertial`,
  `generate_precessing_set` / `PrecessingSet`, `PrecessingSurrogate` (co-precessing 4-mode
  `Surrogate` + SVD/RBF frame model), `validate_precessing`, and `benchmarks/train_precessing.py`.
- Single-spin precession, `q ≤ 3`, `chi1p ≤ 0.5`, `e ≤ 0.2`, `N = 2,572`, 79 held-out TEOB
  precessing waveforms, worst of 5 orientations: median `7.3e-4` (ignoring precession: `0.21`),
  p95 `1.9e-2`, max `8.1e-2`. The tail is at `e > 0.15`, set by the odd co-precessing modes.
  `12.8 ms` per strain (`~90x`).
- The frame model now has its own Rippa-LOO length scales (`meta["frame_features"]`). Reusing the
  co-precessing scales collapsed the `chi1p` and `phiJ` directions and gave a `1.7e-2` median
  that did not converge. Older checkpoints without the key keep the previous behaviour.

**Tooling.** `benchmarks/compare_sxs_v3.py` (NR comparison of any set of checkpoints),
`benchmarks/make_v3_report_assets.py` (figures + archives), CI job `seobnr-precessing`, and a
`run_v30` option in the benchmark workflow. Tests: 89 pass, including live TEOB, SEOBNRv5EHM,
Bilby and precessing tests (WSL2).

## Documentation corrections (2026-12-03, released in 3.0.0)

Checked against the archived result files; no model or result file changed.
- `8000 M` timing: docs quoted the v1.0.0 run (`0.19 ms`, `4,426x`). The archived v1.0.1 re-run
  measured `0.58 ms`, `1,307x` with the same model (mismatches agree).
- Eccentricity recovery in the spin-bias ladder is within `0.5σ` for the eccentric injections, not
  `< 0.3σ` (`e_ref = 0.03` is `0.47σ`).
- The `GW190521_074359` detector-frame mass is `1.4–1.6σ` from the quoted GWTC-2 value, not `< 1σ`.
- The 2.0.0 and 1.0.0 entries below are left as originally written.

## 2.0.0 (2026-12-02): four-pillar landmark release

**Pillar 1 — GR $m$-parity Peters-flux + 1.5PN feature manifold (`--feature-map peters_pn`).**
- Added `eccsur.sampling.peters_flux_enhancement` and `--feature-map peters_pn` / `peters_pn_odd`
  using the smooth anomaly-invariant Peters (1964) quadrupole flux enhancement `F_Peters(e)`,
  1.5PN reduced spin `chi_PN = chi_eff - (38/113) nu (chi1 + chi2)`, and a GR $m$-parity split
  (`1/nu` for even-$m$ modes `(2,2),(4,4)`; antisymmetric `delta = (q-1)/(q+1)` with separate
  Rippa LOO length scales `odd_scales` for odd-$m$ modes `(2,1),(3,3)`).
- On 104 held-out 5-D aligned-spin 4-mode `TEOBResumS-Dalí` waveforms (`N = 2,857` after 3
  LOO-adaptive rounds, CI run `46723311943`), worst-case `(2,2)` white mismatch drops **6.5x**
  vs equal-budget `eff` (`2.25e-3 -> 3.48e-4`, **14x** better than v1.0.1), aLIGO `60 Msun` max
  drops **8.4x** (`4.31e-3 -> 5.11e-4`, `< 1e-3` everywhere), and aLIGO `120 Msun` max drops
  **10.3x** (`1.56e-3 -> 1.51e-4`).
- Single-`np.exp` mode synthesis in `eccsur.surrogate` reduces per-call overhead.

**Pillar 2 — Independent 18-simulation SXS NR 4-model benchmark (`benchmarks/compare_competitors_sxs.py`).**
- Expanded SXS NR validation to 18 public simulations (11 non-spinning + 7 aligned-spin)
  comparing `eccsur v2` (`2.52 ms`, `6.68e-4` median / `1.12e-3` max), `TEOBResumS-Dalí`
  (`202.1 ms`, `6.91e-4` / `4.00e-3`), `SEOBNRv5EHM` (`81.3 ms`, `8.83e-5` median), and `gwNRHME`
  (`376.8 ms`, `4.80e-5` median on the 11 non-spinning runs only), CI run `46855621047`.
- Verified zero-fit blind NR-label evaluation (`7.15e-4` median on `1356` & spinning `0089` in
  `2.88 ms`) and pure emulation floor (`~1.2e-5`, 55x below TEOB-vs-NR and 7x below
  `SEOBNRv5EHM`-vs-NR).
- Tested strict LOO-CV empirical NR-residual calibration on 18 simulations (`8.42e-4 -> 9.04e-4`,
  `improved: false`); kept `eccsur v2` cleanly uncalibrated and documented the negative finding.

**Pillar 3 — Critical TEOB `nu` physical-strain fix, nonlinear 4-detector Bilby PE, SXS NR injections & P-P calibration.**
- **Critical GR physics fix (`eccsur.bilby_plugin`):** Restored the symmetric mass ratio factor
  `nu = m_1 m_2 / (m_1 + m_2)^2` when converting `TEOBResumS` (`use_geometric_units="yes"`, which
  returns `h_{lm} / nu`) to physical strain `(G M / (c^2 D_L)) nu h_TEOB`, verified by
  `test_teob_backend_scales_by_symmetric_mass_ratio_nu` and real GWOSC luminosity distances.
- **Bilby performance & multiprocessing upgrades:** Replaced `scipy.interpolate.CubicSpline` with
  a vectorized 4-point uniform cubic Lagrange stencil (`10x` faster, `2e-8` mismatch), added
  zero-syscall `_SURROGATE_CACHE`, and enabled path-string `surrogate` in `waveform_arguments`
  to avoid pickling 50 MB checkpoints across `npool > 1` workers.
- **6-point nonlinear H1–L1–V1–A1 spin-bias ladder (`SNR = 35`, real 4-mode TEOB injections):**
  Circular-template `chi_eff` bias stays sub-`1σ` below detection (`e <= 0.06`, `ln BF < 2`),
  jumps to `+0.053` (`1.81σ`) right at strong detection (`e = 0.09`, `ln BF = +9.08`), and
  saturates (`1.3–1.7σ`) up to `e = 0.15` (`ln BF = +31.33`), while 4-mode `eccsur v2` removes
  the bias (`|Delta chi_eff| <= 0.010`) and recovers `e_ref` within `< 0.3σ`.
- **3 noisy public SXS NR 4-mode injections (`SNR = 30`, H1–L1–V1–A1):** Recovered `SXS:BBH:1355`
  (`ln BF = +2.28`, `e_rec = 0.081 ± 0.026` vs `0.082`), `SXS:BBH:1364` (`ln BF = +0.17`,
  `chi_eff = -0.001 ± 0.041`), and aligned-spin `SXS:BBH:0089` (`ln BF = +2.21`,
  `chi_eff = -0.221 ± 0.035` vs `-0.250`).
- **LVK-standard Bilby P-P calibration (`H1–L1–V1–A1`):** `N = 32` noisy prior-draw injections
  (median `SNR = 28.9`) pass with **combined Fisher `p = 0.443`** and every parameter in
  `[0.14, 0.76]` (`chirp_mass 0.14`, `mass_ratio 0.21`, `chi_eff 0.47`, `eccentricity 0.76`,
  `luminosity_distance 0.42`, `theta_jn 0.58`).

**Pillar 4 — Real LIGO/Virgo GWOSC open-data Bayesian PE (`benchmarks/run_p4_gwosc_pe.py`).**
- End-to-end 4-mode circular-vs-eccentric Bilby `dynesty` inference on real open GWOSC strain
  (CI run `46856989118`, Tukey-windowed whitened overlays):
  - `GW150914` (H1+L1): `SNR = 24.4`, `M_det = 70.6 ± 2.2` / `70.1 ± 1.9 Msun`, `d_L = 493 ± 89` /
    `501 ± 80 Mpc`, `ln BF = -0.34 ± 0.70`, `90% UL e_20Hz < 0.060` (`e_10Hz < 0.121`).
  - `GW170814` (H1+L1+V1): `SNR = 17.4`, `M_det = 62.1 ± 1.4` / `62.3 ± 1.6 Msun`, `d_L = 575 ± 109`
    / `567 ± 113 Mpc`, `ln BF = -1.24 ± 0.71`, `90% UL e_20Hz < 0.064` (`e_10Hz < 0.130`).
  - `GW190521_074359` (H1+L1): `SNR = 25.0`, `M_det = 91.4 ± 2.5` / `92.1 ± 2.6 Msun`,
    `d_L = 1090 ± 243` / `1127 ± 276 Mpc`, `ln BF = +0.68 ± 0.71`, `90% UL e_20Hz < 0.084`
    (`e_10Hz < 0.167`).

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
