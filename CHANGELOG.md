# Changelog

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
