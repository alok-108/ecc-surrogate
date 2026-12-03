# TEOBResumS-Dalí v1.0.0 complete validation suite (2026-12-01)

All results below were produced in parallel GitHub Actions CI jobs (run `46652150588`; reproduced
bit-for-bit and, for the measurability table, corrected in run `46696592278`)
against real **TEOBResumS-Dalí (`v1.1.2-Dali`)**, real public **SXS Numerical Relativity**
catalog waveforms, and real **PyTorch CPU** neural / Fourier Neural Operator baselines.

---

## 1. Public SXS Numerical Relativity three-way systematics (`v10-sxs-nr`)

Compared 6 public eccentric SXS NR simulations inside our 5-D aligned-spin box against both
real **TEOBResumS-Dalí** (initial `(e0, anomaly)` fitted to each NR run) and our 5-D aligned-spin surrogate
evaluated, with no further tuning, at TEOB's measured `(e_ref, l_ref)` (`N_train = 1382`):

| Simulation | `q` | `chi1, chi2` | Window `[M]` | `e_NR` / `e_TEOB` at `t_meas` | White `MM(sur, TEOB)` | White `MM(TEOB, NR)` | White `MM(sur, NR)` | aLIGO 60 Msun `sur-TEOB` / `TEOB-NR` / `sur-NR` |
|---|---:|---|---|---|---:|---:|---:|---|
| `SXS:BBH:1355` | 1.00 | 0, 0 | `[-2028, 50]` | `0.067` / `0.066` | **2.5e-5** | 6.4e-4 | 7.0e-4 | **7.8e-6** / 1.4e-3 / 1.5e-3 |
| `SXS:BBH:1356` | 1.00 | 0, 0 | `[-4000, 50]` | `0.110` / `0.108` | **2.9e-4** | 6.4e-4 | 9.2e-4 | **2.2e-4** / 1.5e-3 / 1.1e-3 |
| `SXS:BBH:1364` | 2.00 | 0, 0 | `[-2475, 50]` | `—` / `0.048` | **1.9e-6** | 6.9e-4 | 7.3e-4 | **1.3e-6** / 5.0e-4 / 5.3e-4 |
| `SXS:BBH:1365` | 2.00 | 0, 0 | `[-2411, 50]` | `—` / `0.072` | **2.0e-5** | 5.0e-4 | 5.7e-4 | **1.3e-5** / 3.0e-4 / 3.7e-4 |
| `SXS:BBH:1371` | 3.00 | 0, 0 | `[-3141, 50]` | `0.074` / `0.075` | **3.5e-5** | 3.9e-4 | 4.1e-4 | **3.9e-5** / 3.0e-4 / 2.9e-4 |
| `SXS:BBH:0089` | 1.00 | `-0.5, 0` | `[-4000, 50]` | `0.043` / `0.040` | **1.6e-4** | 2.1e-4 | 4.5e-4 | **2.2e-5** / 2.7e-4 / 3.2e-4 |
| **Median (6 runs)** | — | — | — | — | **3.0e-5** | **5.7e-4** | **6.4e-4** | — |

**Key takeaway:** Surrogate emulation error (`3.0e-5` median white; down to `1.3e-6` in aLIGO)
is **~20x–375x smaller** than the underlying EOB-vs-NR waveform systematics (`5.7e-4`–`1.5e-3`).

![SXS NR systematics](../figures/teob_v10_sxs_nr_systematics.png)

---

## 2. Long-window (`-8000 M`) TEOBResumS-Dalí surrogate & 3G measurability (`v10-long-window-3g`)

Extending the modelled window from `4000 M` (`f0 = 0.004`) to `8000 M` (`f0 = 0.0022`, `dt = 2 M`,
`4026` samples; `q in [1, 3], e_ref <= 0.20`, free anomaly, `N_train = 542`, `N_test = 96`):

- **Accuracy (`8000 M`):** white mismatch **`6.6e-7` median / `3.0e-4` max**;
  aLIGO 60 Msun **`4.3e-7` / `3.1e-4`**; aLIGO 120 Msun **`1.6e-7` / `7.7e-5`**.
- **Speed:** **`0.58 ms`** single call (`0.33 ms` batched) vs **`755 ms`** for `TEOBResumS-Dalí`
  (**1,307x single-call speedup**; timing from the archived v1.0.1 CI run, the v1.0.0 run
  measured `0.19 ms` and `4,426x` for the same model).
- **DEIM/EIM empirical time nodes:** `k = 59` (amplitude), `k = 67` (phase), concentrating
  automatically at the high-eccentricity window start (`-8000 M`) and merger (`0 M`).

### `e_min(20 Hz)` at 3 sigma: `4000 M -> 8000 M` (`q = 2.0`, non-spinning, `SNR = 20`)

> **Corrected in v1.0.1** (merger-preserving analysis window; CI run `46696592278`). The earlier
> table showed gains of 1.35x–2.41x in every detector. Most of the aLIGO gain came from the
> suppressed merger.

| Total mass | `f_start` (`4k -> 8k`) | aLIGO (`4k -> 8k`) | LIGO A+ / LIGO-India (`4k -> 8k`) | Cosmic Explorer (`4k -> 8k`) | Einstein Telescope ET-D (`4k -> 8k`) |
|---:|---|---|---|---|---|
| 40 Msun | `27.8 -> 21.7 Hz` | `0.144 -> 0.118` (1.21x) | `0.121 -> 0.096` (1.27x) | `0.112 -> 0.084` (1.33x) | `0.120 -> 0.097` (1.23x) |
| 60 Msun | `18.5 -> 14.5 Hz` | `0.123 -> 0.111` (1.11x) | `0.090 -> 0.075` (1.20x) | `0.075 -> 0.055` (1.36x) | `0.087 -> 0.063` (1.38x) |
| 80 Msun | `13.9 -> 10.9 Hz` | `0.119 -> 0.117` (1.01x) † | `0.077 -> 0.068` (1.14x) | `0.055 -> 0.040` (1.37x) | `0.062 -> 0.047` (1.32x) |
| 100 Msun | `11.1 -> 8.7 Hz` | `0.128 -> 0.131` (0.98x) † | `0.071 -> 0.065` (1.09x) | `0.044 -> 0.033` (1.32x) | `0.050 -> 0.039` (1.28x) |
| 120 Msun | `9.3 -> 7.2 Hz` | `0.144 -> 0.154` (0.93x) † | `0.069 -> 0.066` (1.05x) | `0.037 -> 0.029` (1.25x) | `0.042 -> 0.032` (1.29x) |
| 160 Msun | `6.9 -> 5.4 Hz` | `0.217 -> 0.271` (0.80x) † | `0.073 -> 0.074` (0.99x) † | `0.031 -> 0.026` (1.17x) | `0.031 -> 0.022` (1.40x) |

† = `3 sigma_e` at the window start exceeds the model's `e_max = 0.2` (not measurable within the model).

The longer window adds inspiral at lower frequency, so it helps exactly where the detector can
see that band:
- `CE` and `ET-D` gain 1.2x–1.4x at every mass;
- `A+` (`f_low = 10 Hz`) gains up to 1.27x at low mass;
- `aLIGO` (`f_low = 20 Hz`) gains little or nothing: the added cycles lie below its band.

The best threshold is `ET-D` at `160 Msun`: `e_min(20 Hz) = 0.0219` at SNR = 20, about `0.0044` at
SNR = 100 (`CE`: `0.0263`).

![Long window 8000 M 3G study](../figures/teob_v10_long_window_3g.png)

---

## 3. Polyharmonic RBF vs Learned Neural & FNO Surrogates (`v10-neural-vs-rbf`)

Exact apples-to-apples comparison on identical 5-D aligned-spin `TEOBResumS-Dalí` training
(`N = 1382`) and held-out test (`N = 104`) waveforms, using the same `(chi_eff, chi_a, e cos l, e sin l)` coordinates:

| Surrogate architecture | Fit time | Params | White med / max | aLIGO 60 Msun med / max | aLIGO 120 Msun med / max | Single call | Batched / wf |
|---|---:|---:|---|---|---|---|---|
| **SVD + Quintic RBF (`eccsur`)** | **22.9 s** | exact | **7.8e-5 / 1.1e-2** | **8.6e-5 / 7.9e-3** | **2.3e-5 / 2.8e-3** | **0.29 ms** | 0.097 ms |
| **Direct FNO-1D (PyTorch)** | 249.0 s | 673k | 2.9e-3 / 1.3e-2 | 3.2e-3 / 2.2e-2 | 2.9e-3 / 2.4e-2 | 1.89 ms | 0.312 ms |
| **SVD + Random Fourier** | 3.9 s | 147k | 3.1e-3 / 8.5e-2 | 4.0e-3 / 9.7e-2 | 1.1e-3 / 2.9e-2 | 0.30 ms | **0.065 ms** |
| **SVD + ResMLP (PyTorch)** | 66.5 s | 602k | 1.3e-1 / 6.3e-1 | 2.8e-2 / 2.1e-1 | 6.6e-3 / 6.2e-2 | 0.67 ms | 0.079 ms |

**Key takeaway:** On smooth 5-D waveform manifolds at `N ~ 1,400`, exact meshfree polyharmonic
RBF beats the best neural operator (`Direct FNO-1D`) by **38x in median accuracy**, **11x in
fit time**, and **6.4x in single-call latency**. Among learned architectures, global spectral
convolutions (`FNO-1D`) outperform coefficient-wise `ResMLP` by **43x** because they preserve
time-domain phase coherence, while fixed-width networks offer `O(1)` scaling for massive
training sets (`N >> 10^4`, e.g. 7-D/9-D precessing eccentric binaries).

![RBF vs Neural and FNO](../figures/teob_v10_neural_vs_rbf.png)

Full JSON archives:
- [teob_v10_sxs_nr_2026-12-01.json](teob_v10_sxs_nr_2026-12-01.json)
- [teob_v10_long_window_3g_2026-12-01.json](teob_v10_long_window_3g_2026-12-01.json)
- [teob_v10_neural_vs_rbf_2026-12-01.json](teob_v10_neural_vs_rbf_2026-12-01.json)
