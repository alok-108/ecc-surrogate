# TEOBResumS-Dalí v2.0.0 Complete 4-Pillar Validation & Science Suite (2026-12-02)

Every number below is produced from real **TEOBResumS-Dalí (`v1.1.2-Dali`)**, real public **SXS
Numerical Relativity** (`v3.0.0` catalog, 18 simulations), real **`SEOBNRv5EHM`** (`pyseobnr`),
real **`gwNRHME`** (`NRHybSur3dq8-gwNRHME`), real **Bilby + `dynesty`** 4-detector H1–L1–V1–A1
Bayesian parameter estimation, and real **LIGO/Virgo GWOSC** open gravitational-wave strain.

---

## Pillar 1: GR $m$-Parity Peters-Flux + 1.5PN Feature Manifold (`peters_pn`)

- **Archive:** [teob_v20_p1_peters_2026-12-01.json](teob_v20_p1_peters_2026-12-01.json)
- **Figure:** [teob_v20_p1_peters.png](../figures/teob_v20_p1_peters.png)
- **CI run:** `46723311943` (104 uniformly drawn held-out 5-D aligned-spin 4-mode `TEOBResumS-Dalí` waveforms, `q in [1, 3]`, `|chi1|, |chi2| <= 0.5`, `e_ref <= 0.20`, free anomaly, `t in [-4000, +50] M`)

Controlled comparison of `--spin-basis eff` vs `--feature-map peters_pn` across identical base and
3-round Rippa LOO-adaptive training sets:

| Stage (`N_train`) | Features | `(2,2)` White med / p95 / **max** | `(2,2)` aLIGO 60 Msun med / **max** | `(2,2)` aLIGO 120 Msun med / **max** | 4-mode `60°` / `90°` (`60 Msun`) **max** | Single call |
|---|---:|---|---|---|---|---:|
| Base (`1,552`) | `eff` | `7.15e-5 / 3.15e-3 / 1.05e-2` | `6.11e-5 / 1.02e-2` | `1.43e-5 / 4.22e-3` | `2.26e-2 / 2.50e-2` | 1.75 ms |
| Base (`1,552`) | `peters_pn` | `3.34e-5 / 1.04e-3 / 3.45e-3` | `2.67e-5 / 4.72e-3` | `8.78e-6 / 1.50e-3` | `6.38e-3 / 1.02e-2` | 2.05 ms |
| Adaptive R1 (`1,988`) | `eff` | `4.54e-5 / 2.16e-3 / 1.16e-2` | `4.06e-5 / 8.21e-3` | `1.21e-5 / 1.57e-3` | `1.56e-2 / 2.11e-2` | 1.92 ms |
| Adaptive R1 (`1,988`) | `peters_pn` | `1.90e-5 / 3.32e-4 / 2.13e-3` | `1.31e-5 / 3.64e-3` | `4.68e-6 / 1.15e-3` | `8.35e-3 / 1.14e-2` | 2.10 ms |
| Adaptive R2 (`2,423`) | `eff` | `5.36e-5 / 1.04e-3 / 6.01e-3` | `4.05e-5 / 4.91e-3` | `9.82e-6 / 1.57e-3` | `7.50e-3 / 8.41e-3` | 2.12 ms |
| Adaptive R2 (`2,423`) | `peters_pn` | `1.61e-5 / 1.13e-4 / 9.74e-4` | `1.10e-5 / 7.22e-4` | `3.54e-6 / 1.84e-4` | `2.68e-3 / 4.24e-3` | 2.30 ms |
| Adaptive R3 (`2,857`) | `eff` | `2.72e-5 / 7.18e-4 / 2.25e-3` | `1.86e-5 / 4.31e-3` | `5.11e-6 / 1.56e-3` | `1.02e-2 / 1.21e-2` | 2.19 ms |
| **Adaptive R3 (`2,857`)** | **`peters_pn`** | **`1.38e-5 / 1.09e-4 / 3.48e-4`** | **`9.25e-6 / 5.11e-4`** | **`2.77e-6 / 1.51e-4`** | **`3.50e-3 / 6.24e-3`** | **2.67 ms** |

**Key takeaway:** Breaking the `< 1e-3` worst-case barrier across the entire 5-D aligned-spin
eccentric box (`3.48e-4` white max, `5.11e-4` aLIGO 60 Msun max, `1.51e-4` aLIGO 120 Msun max) —
a **6.5x–10.3x worst-case improvement** over `eff` at identical budget (`14x` better than v1.0.1's
`4.9e-3`).

![Pillar 1 Peters-PN breakthrough](../figures/teob_v20_p1_peters.png)

---

## Pillar 2: Independent Multi-Model SXS Numerical Relativity Benchmark (`18` simulations)

- **Archive:** [teob_v20_p2_sxs_competitors_2026-12-02.json](teob_v20_p2_sxs_competitors_2026-12-02.json)
- **Figure:** [teob_v20_p2_sxs_competitors.png](../figures/teob_v20_p2_sxs_competitors.png)
- **CI run:** `46855621047` (11 non-spinning + 7 aligned-spin public SXS NR simulations)

### Aggregate 4-Model Comparison

| Model | Coverage (`18` SXS runs) | Median runtime | `(2,2)` White med / **max** | `(2,2)` aLIGO 60 Msun med | 4-mode `60°` white med | Speedup vs model |
|---|---:|---:|---|---|---|---:|
| **`eccsur v2` (`peters_pn`, 4-mode)** | **18 / 18** | **2.52 ms** | **`6.68e-4 / 1.12e-3`** | `8.34e-4` | `1.81e-3` | **1x (baseline)** |
| **`eccsur v2` blind NR labels (zero fit)** | **2 / 2** (`1356`, `0089`) | **2.88 ms** | **`7.15e-4 / 9.25e-4`** | `1.07e-3` | `1.32e-3` | **0.9x** |
| `TEOBResumS-Dalí v1.1.2-Dali` | 18 / 18 | 202.1 ms | `6.91e-4 / 4.00e-3` | `9.16e-4` | `1.77e-3` | **80x faster** |
| `SEOBNRv5EHM` (`pyseobnr`) | 18 / 18 | 81.3 ms | **`8.83e-5`** / `7.95e-2` † | **`1.61e-4`** | **`1.06e-4`** | **32x faster** |
| `gwNRHME` (`NRHybSur3dq8-gwNRHME`) | 11 / 18 (non-spinning only) | 376.8 ms | **`4.80e-5`** / `1.05e-1` † | **`8.18e-5`** | `1.60e-2` | **149x faster** |

† `SEOBNRv5EHM` (`1358`, `0323`) and `gwNRHME` (`1358`) had 2-D initial-condition optimizer misses
on 1–2 short-window cases; their medians across all converged runs accurately reflect their
underlying NR calibration.

### Per-Simulation `(2,2)` White Mismatch vs SXS NR

| SXS ID | `q` | `(chi1, chi2)` | `Sur vs TEOB` (emul.) | `eccsur v2` vs NR | `TEOB-Dalí` vs NR | `SEOBNRv5EHM` vs NR | `gwNRHME` vs NR | Blind NR |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `SXS:BBH:1355` | 1.00 | `(0.00, 0.00)` | `2.97e-5` | `7.30e-4` | `6.41e-4` | `4.04e-3` | `4.06e-3` | — |
| `SXS:BBH:1356` | 1.00 | `(0.00, 0.00)` | `1.05e-5` | `7.11e-4` | `6.39e-4` | `3.99e-5` | `4.06e-5` | `9.25e-4` |
| `SXS:BBH:1357` | 1.00 | `(0.00, 0.00)` | `9.90e-7` | `4.53e-4` | `4.60e-4` | `3.44e-4` | `3.52e-4` | — |
| `SXS:BBH:1358` | 1.00 | `(0.00, 0.00)` | `2.62e-6` | `7.05e-4` | `9.06e-4` | `7.95e-2` | `1.05e-1` | — |
| `SXS:BBH:1359` | 1.00 | `(0.00, 0.00)` | `7.54e-7` | `1.09e-3` | `1.08e-3` | `1.37e-4` | `1.37e-4` | — |
| `SXS:BBH:1364` | 2.00 | `(0.00, 0.00)` | `2.15e-5` | `5.38e-4` | `6.94e-4` | `2.16e-5` | `2.37e-5` | — |
| `SXS:BBH:1365` | 2.00 | `(0.00, 0.00)` | `2.54e-5` | `6.08e-4` | `4.96e-4` | `4.95e-5` | `4.98e-5` | — |
| `SXS:BBH:1366` | 2.00 | `(0.00, 0.00)` | `1.12e-5` | `8.37e-4` | `8.67e-4` | `5.08e-5` | `4.80e-5` | — |
| `SXS:BBH:1367` | 2.00 | `(0.00, 0.00)` | `4.46e-6` | `1.09e-3` | `2.04e-3` | `3.02e-5` | `3.00e-5` | — |
| `SXS:BBH:1371` | 3.00 | `(0.00, 0.00)` | `2.07e-5` | `4.33e-4` | `3.88e-4` | `4.42e-5` | `4.77e-5` | — |
| `SXS:BBH:1372` | 3.00 | `(0.00, 0.00)` | `2.54e-5` | `6.89e-4` | `4.00e-3` | `3.40e-5` | `3.52e-5` | — |
| `SXS:BBH:0089` | 1.00 | `(-0.50, 0.00)` | `1.65e-4` | `3.01e-4` | `2.10e-4` | `2.99e-4` | — | `5.06e-4` |
| `SXS:BBH:0309` | 1.22 | `(+0.33, -0.44)` | `2.32e-5` | `5.37e-4` | `6.05e-4` | `8.98e-5` | — | — |
| `SXS:BBH:0319` | 1.22 | `(+0.33, -0.44)` | `1.15e-5` | `6.94e-4` | `7.26e-4` | `1.82e-4` | — | — |
| `SXS:BBH:0320` | 1.22 | `(+0.33, -0.44)` | `1.30e-5` | `6.47e-4` | `7.09e-4` | `1.77e-4` | — | — |
| `SXS:BBH:0321` | 1.22 | `(+0.33, -0.44)` | `7.52e-6` | `2.98e-4` | `3.02e-4` | `8.68e-5` | — | — |
| `SXS:BBH:0322` | 1.22 | `(+0.33, -0.44)` | `2.72e-5` | `5.90e-4` | `6.88e-4` | `7.94e-5` | — | — |
| `SXS:BBH:0323` | 1.22 | `(+0.33, -0.44)` | `9.39e-6` | `1.12e-3` | `1.11e-3` | `4.79e-2` | — | — |

**Honest scientific takeaways:**
1. `eccsur v2`'s pure emulation floor (`median ~1.2e-5` vs `TEOBResumS-Dalí`) is **55x smaller**
   than `TEOBResumS-Dalí`'s NR gap (`6.91e-4`) and **7x smaller** than `SEOBNRv5EHM`'s NR gap
   (`8.83e-5`), while running **32x faster than `SEOBNRv5EHM`**, **80x faster than `TEOB`**, and
   **149x faster than `gwNRHME`**, with full 5-D aligned-spin support (`gwNRHME` is non-spinning
   only).
2. `SEOBNRv5EHM` is roughly `8x` closer to SXS NR than `TEOBResumS-Dalí` (`8.83e-5` vs `6.91e-4`).
   Porting `eccsur`'s `peters_pn` surrogate engine onto `SEOBNRv5EHM` is an immediate next-paper
   opportunity combining sub-`1e-4` NR accuracy with `~2.5 ms` evaluation speed.
3. Strict LOO-CV of an empirical RBF NR-residual calibration on only 18 runs (`[-1500, +40] M`)
   degrades accuracy (`8.42e-4 -> 9.04e-4` median, `improved: false`), confirming that sparse
   5-D NR-residual fitting overfits; `eccsur v2` is kept uncalibrated.

![Pillar 2 18-SXS 4-Model Comparison](../figures/teob_v20_p2_sxs_competitors.png)

---

## Pillar 3: Nonlinear 4-Detector H1–L1–V1–A1 Bilby PE, SXS NR Injections & P-P Calibration

- **Archive:** [teob_v20_p3_bilby_pe_pp_2026-12-02.json](teob_v20_p3_bilby_pe_pp_2026-12-02.json)
- **Figure:** [teob_v20_p3_bilby_pe_pp.png](../figures/teob_v20_p3_bilby_pe_pp.png)

### 3A. Nonlinear Circular-vs-Eccentric Spin-Bias & Bayes-Factor Ladder (Real 4-Mode `TEOBResumS-Dalí` Injections)

4-detector **H1–L1–V1–A1 (LIGO-India A+)** network, `SNR = 35`, `M_tot = 60 Msun, q = 2.0, chi1 = 0.2,
chi2 = -0.1 (chi_eff = +0.10), iota = 45°, l_ref = 1.2`, CI run `46856989118`:

| True `e_ref` (`-4000 M`) | `ln BF_{ecc/circ}` | Circular `Delta chi_eff` (`±1σ`) | Circular bias `[σ]` | `eccsur` 4-mode `Delta chi_eff` (`±1σ`) | Recovered `e_ref` (`±1σ`) |
|---:|---:|---|---:|---|---|
| `0.0000` | `-2.66` | `+0.0032 ± 0.0293` | `0.11σ` | `-0.0023 ± 0.0276` | `0.0109 ± 0.0102` |
| `0.0300` | `-1.74` | `+0.0159 ± 0.0292` | `0.55σ` | `+0.0099 ± 0.0311` | `0.0231 ± 0.0147` |
| `0.0600` | `+1.61` | `-0.0061 ± 0.0284` | `0.22σ` | `+0.0023 ± 0.0311` | `0.0574 ± 0.0192` |
| `0.0900` | **`+9.08`** | **`+0.0531 ± 0.0294`** | **`1.81σ`** | **`+0.0104 ± 0.0319`** | **`0.0851 ± 0.0168`** |
| `0.1200` | **`+18.35`** | **`+0.0391 ± 0.0231`** | **`1.70σ`** | **`+0.0075 ± 0.0320`** | **`0.1169 ± 0.0147`** |
| `0.1497` | **`+31.33`** | **`+0.0357 ± 0.0269`** | **`1.33σ`** | **`+0.0037 ± 0.0336`** | **`0.1484 ± 0.0134`** |

**Key physics finding:** Below Bayesian detectability (`e_ref <= 0.06`, `ln BF < 2`), circular-template
effective-spin bias stays sub-`1σ` (`0.11–0.55σ`). Right as eccentricity crosses strong Bayesian
detection (`e_ref = 0.09`, `ln BF = +9.08`), circular bias jumps to `1.81σ` and **saturates** at
`+0.036–0.053` (`1.3–1.8σ`) rather than growing quadratically, closely tracking the inclined 4-mode
linear Cutler–Vallisneri turnover; meanwhile, 4-mode `eccsur v2` removes the bias (`|Delta chi_eff|
<= 0.010` everywhere) and recovers `e_ref` within `0.5σ` for every eccentric injection (`< 0.3σ` for `e_ref >= 0.06`).

### 3B. Noisy Public SXS Numerical Relativity 4-Mode Injections (H1–L1–V1–A1, `SNR = 30`)

Full noisy Gaussian realizations in H1–L1–V1–A1 recovered with `eccsur v2` (zero inverse crime,
independent SXS NR truth waveforms):

| SXS NR Injection | Truth `(M_tot, q, chi_eff, d_L, e_ref)` | `ln BF_{ecc/circ}` | `eccsur` `M_tot` `[Msun]` | `eccsur` `chi_eff` | `eccsur` `e_ref` | `eccsur` `d_L` `[Mpc]` | Circular `chi_eff` |
|---|---|---:|---|---|---|---|---|
| `SXS:BBH:1355` | `(77.0, 1.00, 0.000, 1572, 0.082)` | **`+2.28`** | `77.2 ± 1.3` | `+0.005 ± 0.044` | **`0.081 ± 0.026`** | `1818 ± 243` | `+0.030 ± 0.044` |
| `SXS:BBH:1364` | `(78.0, 2.00, 0.000, 1421, 0.070)` | `+0.17` | `79.2 ± 1.4` | `-0.001 ± 0.041` | `0.038 ± 0.023` | `1511 ± 124` | `+0.018 ± 0.040` |
| `SXS:BBH:0089` (spinning) | `(60.0, 1.00, -0.250, 1213, 0.034)` | **`+2.21`** | `60.5 ± 0.7` | **`-0.221 ± 0.035`** | `0.063 ± 0.023` | `1407 ± 188` | `-0.248 ± 0.038` |

### 3C. LVK-Standard Multi-Detector Bilby P-P Calibration (`H1–L1–V1–A1`)

`N = 32` independent noisy H1–L1–V1–A1 injections drawn directly from the recovery prior (median
network `SNR = 28.9`, 4-mode `eccsur v2` with analytical time and distance marginalization):

| Parameter | Mean credible quantile | KS `p`-value | Status |
|---|---:|---:|---|
| `chirp_mass` | `0.539` | `0.1367` | Calibrated |
| `mass_ratio` | `0.556` | `0.2068` | Calibrated |
| `chi_eff` | `0.455` | `0.4734` | Calibrated |
| **`eccentricity`** | **`0.530`** | **`0.7584`** | **Calibrated** |
| **`luminosity_distance`** | **`0.543`** | **`0.4170`** | **Calibrated** |
| `theta_jn` | `0.536` | `0.5751` | Calibrated |
| **Combined Fisher test** | — | **`0.4428`** | **Unbiased** |

Every single marginal KS `p`-value lies cleanly within `[0.14, 0.76]` and all 6 empirical CDFs
track the diagonal well inside the 68% / 95% binomial bands, statistically verifying both the
`eccsur v2` waveform likelihood and the exact TEOB `nu` physical-strain amplitude scaling.

![Pillar 3 Nonlinear Bilby PE, Spin Bias & P-P Calibration](../figures/teob_v20_p3_bilby_pe_pp.png)

---

## Pillar 4: Real Universe LIGO/Virgo GWOSC Open-Data Bayesian PE

- **Archive:** [teob_v20_p4_gwosc_events_2026-12-02.json](teob_v20_p4_gwosc_events_2026-12-02.json)
- **Figure:** [teob_v20_p4_gwosc_events.png](../figures/teob_v20_p4_gwosc_events.png)
- **CI run:** `46856989118` (with exact TEOB `nu` physical-strain scaling and 0.2 s Tukey-windowed whitening)

| Event (Network, Run) | Matched SNR | Model | `M_tot,det` `[Msun]` | `q` | `chi_eff` | `d_L` `[Mpc]` | `ln BF_{ecc/circ}` | `90% UL` (`e_ref / e_20Hz / e_10Hz`) | GWTC-1/2 Ref `(M_det, chi_eff, d_L)` |
|---|---:|---|---|---|---|---|---:|---|---|
| **`GW150914`** (H1+L1, O1) | `24.4` | Circ / Ecc | `70.6±2.2` / `70.1±1.9` | `1.12±0.10` / `1.12±0.10` | `-0.05±0.07` / `-0.07±0.07` | `493±89` / `501±80` | **`-0.34 ± 0.70`** | `0.079 / 0.060 / 0.121` (`f_ref = 15.2 Hz`) | `(70.6, -0.01, 440 +150/-170)` |
| **`GW170814`** (H1+L1+V1, O2) | `17.4` | Circ / Ecc | `62.1±1.4` / `62.3±1.6` | `1.23±0.19` / `1.26±0.19` | `+0.06±0.06` / `+0.06±0.07` | `575±109` / `567±113` | **`-1.24 ± 0.71`** | `0.074 / 0.064 / 0.130` (`f_ref = 17.3 Hz`) | `(62.6, +0.07, 580 +160/-210)` |
| **`GW190521_074359`** (H1+L1, O3a) | `25.0` | Circ / Ecc | `91.4±2.5` / `92.1±2.6` | `1.44±0.22` / `1.35±0.19` | `+0.06±0.06` / `+0.05±0.07` | `1090±243` / `1127±276` | **`+0.68 ± 0.71`** | `0.143 / 0.084 / 0.167` (`f_ref = 11.7 Hz`) | `(88.0, +0.09, 1240 +400/-570)` |

Effective spins and luminosity distances agree with the quoted GWTC-1/2 references within about `1σ`
(as do the `GW150914` and `GW170814` detector-frame masses; the `GW190521_074359` mass is
`1.4–1.6σ` high, reference uncertainty not included), with no statistically significant
evidence for orbital eccentricity (`|ln BF_{ecc/circ}| <= 1.24`), and Tukey-whitened time-domain
overlays locking cleanly onto the observed merger waveforms in H1, L1, and V1.

![Pillar 4 Real GWOSC Events](../figures/teob_v20_p4_gwosc_events.png)
