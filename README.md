# ecc-surrogate

[![PyPI](https://img.shields.io/pypi/v/ecc-surrogate)](https://pypi.org/project/ecc-surrogate/)
[![CI](https://github.com/alok-108/ecc-surrogate/actions/workflows/ci.yml/badge.svg)](https://github.com/alok-108/ecc-surrogate/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25247159.svg)](https://doi.org/10.5281/zenodo.25247159)

**Status: research beta.** An actively developed, research-grade package for fast eccentric
binary-black-hole waveform surrogates. The aligned-spin models are validated against their
underlying models and against public numerical relativity. The precessing model is experimental.
The project has not yet been independently reproduced, so check the [model cards](docs/MODEL_CARDS.md)
for each model's domain and error budget before using it for inference.

Fast multi-mode eccentric surrogate models and residual-eccentricity parameter-estimation tools
for the effective-one-body waveform models **TEOBResumS-Dalí** and (since v3.0) **SEOBNRv5EHM**,
with a prototype for precessing eccentric binaries. Evaluates
4-mode aligned-spin eccentric binary-black-hole waveforms in **`2.5 ms`** (`0.58 ms` for 3-D
`8000 M` `(2,2)`) on CPU — **`32x` to `1,307x`** faster than time-domain EOB and NR-hybrid
models — with drop-in **Bilby** and **Relative Binning** support to answer **how well residual
eccentricity can be measured**.

### 4-Minute Technical Walkthrough (Narrated Video)

[![Watch the 4-minute narrated ecc-surrogate technical walkthrough](docs/figures/explainer_video_thumb.png)](https://github.com/alok-108/ecc-surrogate/releases/download/v3.1.0/ecc_surrogate_explainer.mp4)

> **[Download / Watch Full Walkthrough (`ecc_surrogate_explainer.mp4`, 1080p, 4:17, 24.6 MB)](https://github.com/alok-108/ecc-surrogate/releases/download/v3.1.0/ecc_surrogate_explainer.mp4)** — covers the eccentric PE bottleneck, Peters-PN coordinate map, live `seobnr-v3` SVD+DEIM evaluation, `e <= 0.4` & 7-D precessing prototype, 18-simulation SXS NR benchmark, Bilby P-P test & real GWOSC detections, and PyPI `v3.1.0` quickstart.

> **Release `v3.2.0` (Dec 2026):** Astrophysics ecosystem & production PE upgrades:
> - **Physical `f_ref` (Hz) + 1.5PN/Peters early-inspiral hybrid (`eccsur.hybrid`):** extend
>   `4000 M` checkpoints back down to `f_low = 20 Hz` for light BBHs (`M ~ 20–40 Msun`, e.g.
>   `4,051 -> 46,680` samples at `25 Msun`), plus bidirectional `reference_frequency` (Hz) mapping.
> - **PyCBC + Precessing Bilby plugins (`eccsur.pycbc_plugin`, `eccsur.bilby_plugin`):**
>   registered `pycbc.waveform.td/fd` entry points (`eccsur_seobnr`, `eccsur_teob`,
>   `eccsur_teob_e040`), `eccsur_precessing_*` Bilby adapters, and `fallback_model` routing.
> - **Differentiable batched & JAX engine + conformal UQ (`eccsur.jax_backend`, `eccsur.uq`):**
>   exact analytical 5-D Jacobians `d(amp, phase)/dtheta`, optional `jax.jit` + `vmap` for
>   `jim` / `dingo-gw`, conformal Rippa-LOO error gating, `CITATION.cff`, and LVK examples.
>
> **Release `v3.1.0` (Dec 2026):** usability and release quality, with no model changes.
> - **Checkpoints by name:** `eccsur download-model seobnr-v3` and `eccsur.load_model("seobnr-v3")`
>   fetch pretrained checkpoints and verify their SHA-256 before use.
> - **[Model cards](docs/MODEL_CARDS.md):** each model's domain, accuracy and limitations.
> - **Clearer failures:** clear errors for corrupt checkpoints.
> - **Wider testing:** CI installs the built wheel and sdist into clean environments on Linux,
>   Windows and macOS, on Python 3.10 to 3.12.
>
> **Release `v3.0.0` (Dec 2026):** a surrogate trained on **SEOBNRv5EHM**, `8x` closer to
> SXS NR than the TEOB-trained v2 (17 of 18 simulations); a TEOB surrogate reaching
> **`e ≤ 0.4`**; and a **7-D precessing eccentric** prototype. Full report:
> [v30_complete_2026-12-04.md](docs/results/v30_complete_2026-12-04.md) · details in
> [v3.0.0 highlights](#v300-highlights) below.
>
> **Release `v2.0.0` (Dec 2026):** Every physics number below is verified against real
> **TEOBResumS-Dalí (`v1.1.2-Dali`)**, **18 public SXS Numerical Relativity** simulations
> alongside **`SEOBNRv5EHM`** and **`gwNRHME`**, full 4-detector **H1–L1–V1–A1 Bilby + `dynesty`**
> Bayesian PE & P-P calibration, and real **LIGO/Virgo GWOSC** open strain (`GW150914`,
> `GW170814`, `GW190521_074359`).
> Full report: [teob_v20_complete_2026-12-02.md](docs/results/teob_v20_complete_2026-12-02.md) ·
> Interactive offline report: [docs/index.html](docs/index.html).

---

## v3.0.0 Highlights

All numbers are from held-out test waveforms or public SXS NR, run on a 4-core laptop CPU.

| Model (v3.0) | Box | `N_train` | Test (2,2) white med / **max** | aLIGO `60 Msun` **max** | Inclined 4-mode **max** | Call | Speedup |
|---|---|---:|---|---|---|---:|---:|
| **SEOBNRv5EHM 5-D, 4 modes** | `q ≤ 3`, `\|chi\| ≤ 0.5`, `e ≤ 0.2` | 2,936 | **`6.1e-6 / 3.7e-4`** | `2.5e-4` | `3.3e-4` | 3.4 ms | 253x |
| TEOBResumS-Dalí 5-D, 4 modes, high `e` | same, `e ≤ 0.4` | 3,281 | `1.5e-4 / 9.9e-3` | `6.8e-3` | `9.6e-3` | 4.9 ms | 267x |
| TEOBResumS-Dalí 7-D precessing (prototype) | `q ≤ 3`, `chi1p ≤ 0.5`, `e ≤ 0.2` | 2,572 | `7.3e-4 / 8.1e-2` † | `1.6e-1` † | (included) | 12.8 ms | ~90x |

† Precessing: complex strain, worst of 5 orientations, all `l ≤ 4` modes of the truth. Ignoring
precession (the v2 aligned model) costs `0.21` median on the same test set.

- **Closer to Numerical Relativity.** On the 18 public SXS simulations of Pillar 2, using the
  same protocol, the SEOBNRv5EHM-trained surrogate has a (2,2) median of **`8.2e-5`**, against
  `6.7e-4` for v2 (`8x`). Its 4-mode 60° median is **`9.2e-5`** against `1.8e-3` (`20x`).
  - It is better on 17 of 18. On `SXS:BBH:0089` (`q = 1`, `chi1 = -0.5`, a corner of the box) it is
    worse (`7.9e-4` vs `3.0e-4`) because of surrogate emulation error.
- **Higher eccentricity has a cost.** The `e ≤ 0.4` model's median goes from `2.5e-5` (`e < 0.1`)
  to `1.6e-3` (`e > 0.3`), and its worst case is `9.9e-3`. Below `e = 0.2` the v2 model is more
  accurate.
- **Precessing prototype.** It uses co-precessing modes plus a minimal-rotation frame in a
  canonical source frame at `t_ref`.
  - The decomposition is exact: power is preserved to `1e-15`.
  - 61% of test cases are below `1e-3`, and 91% below `1e-2`. The tail comes from the odd modes at
    `e > 0.15`.
  - It is not yet connected to Bilby.
- Two bugs were found and fixed during the work: the SEOBNRv5EHM phase branch (odd modes) and the
  frame length scales of the precessing model. See the
  [report](docs/results/v30_complete_2026-12-04.md) and [METHOD.md §14–16](docs/METHOD.md).

![v3 vs v2 against SXS NR](docs/figures/v30_sxs_seobnr_vs_teob.png)

```python
from eccsur import load_model

seob = load_model("seobnr-v3")             # downloads once, verifies SHA-256; same API as v2
wf = seob(q=2.0, chi1=0.2, chi2=-0.1, ecc=0.08, anomaly=1.0)

prec = load_model("precessing-v3")         # experimental
h = prec.strain(inclination=1.0, q=2.0, chi1=0.1, chi2=0.0, chi1p=0.3, phiJ=1.0, ecc=0.05, anomaly=2.0)
```

---

## Verified v2.0.0 Four-Pillar Highlights

### Pillar 1 — GR $m$-Parity Peters-Flux + 1.5PN Manifold (`< 1e-3` worst-case everywhere)

Embedding the 5-D aligned-spin parameter box (`q in [1, 3]`, `|chi1|, |chi2| <= 0.5`,
`e_ref <= 0.20`, free anomaly, 4 modes `(2,2), (2,1), (3,3), (4,4)`, `t in [-4000, +50] M`) onto
the smooth General Relativity Peters-flux + 1.5PN reduced-spin manifold (`--feature-map peters_pn`,
with symmetric `1/nu` for even-$m$ modes and antisymmetric `delta = (q - 1)/(q + 1)` for odd-$m$
modes, plus 3 rounds of Rippa LOO-adaptive refinement to `N = 2,857`) breaks the `< 1e-3`
worst-case barrier across the entire 5-D box (`104` held-out real `TEOBResumS-Dalí` waveforms):

| Model (`v2.0` vs `v1.0.1` & `8000 M` 3-D) | Window | Modes | `N_train` | `(2,2)` White med / **max** | aLIGO `60 Msun` med / **max** | aLIGO `120 Msun` med / **max** | Single call | Speedup |
|---|---|---|---:|---|---|---|---|---:|
| **`v2.0` 5-D Aligned-Spin (`peters_pn`)** | **`-4000 M`** | **`(2,2),(2,1),(3,3),(4,4)`** | **2,857** | **`1.38e-5 / 3.48e-4`** | **`9.25e-6 / 5.11e-4`** | **`2.77e-6 / 1.51e-4`** | **2.5–2.7 ms** | **80–124x** |
| Equal-budget `eff` control (`v1` features) | `-4000 M` | `(2,2),(2,1),(3,3),(4,4)` | 2,857 | `2.72e-5 / 2.25e-3` | `1.86e-5 / 4.31e-3` | `5.11e-6 / 1.56e-3` | 2.19 ms | 151x |
| `v1.0.1` 5-D Aligned-Spin (`eff`, 2 rounds) | `-4000 M` | `(2,2),(2,1),(3,3),(4,4)` | 2,137 | `3.6e-5 / 4.9e-3` | `3.5e-5 / 3.6e-3` | `9.1e-6 / 8.8e-4` | 1.7–2.0 ms | 135–153x |
| Long-window 3-D `q 1–3, e <= 0.2` | `-8000 M` | `(2,2)` | 542 | `6.6e-7 / 3.0e-4` | `4.3e-7 / 3.1e-4` | `1.6e-7 / 7.7e-5` | **0.58 ms** | **1,307x** |

- **6.5x–10.3x lower worst-case mismatch** vs equal-budget `eff` (**14x** better than `v1.0.1`'s
  `4.9e-3`), and **2.9x** lower worst-case 4-mode inclined polarization mismatch (`3.50e-3` at
  `60°`, `6.24e-3` at `90°`, `60 Msun`).
- Higher modes are decomposed in the co-orbital frame `h^{co}_{lm} = h_{lm} exp(+i (m/2) phi_22)`
  and match `TEOBResumS`'s `compute_hpc` to `< 1e-12`.

![Pillar 1 Peters-PN breakthrough](docs/figures/teob_v20_p1_peters.png)

---

### Pillar 2 — Independent 18-Simulation SXS NR Multi-Model Benchmark

Benchmarked across **18 public eccentric SXS NR simulations** (`11` non-spinning `1355–1359,
1364–1367, 1371–1372` + `7` aligned-spin `0089, 0309, 0319–0323`) against **`TEOBResumS-Dalí`**,
**`SEOBNRv5EHM`** (`pyseobnr`), and **`gwNRHME`** (`NRHybSur3dq8-gwNRHME`) in a unified CI run:

| Model | SXS Coverage | Median call | `(2,2)` White med / **max** | aLIGO `60 Msun` med | 4-mode `60°` white med | `eccsur v2` speedup |
|---|---:|---:|---|---|---|---:|
| **`eccsur v2` (`peters_pn`, 4-mode)** | **18 / 18** | **2.52 ms** | **`6.68e-4 / 1.12e-3`** | `8.34e-4` | `1.81e-3` | **1x** |
| **`eccsur v2` blind NR labels (zero fit)** | **2 / 2** (`1356`, `0089`) | **2.88 ms** | **`7.15e-4 / 9.25e-4`** | `1.07e-3` | `1.32e-3` | **0.9x** |
| `TEOBResumS-Dalí v1.1.2-Dali` | 18 / 18 | 202.1 ms | `6.91e-4 / 4.00e-3` | `9.16e-4` | `1.77e-3` | **80x faster** |
| `SEOBNRv5EHM` (`pyseobnr`) | 18 / 18 | 81.3 ms | **`8.83e-5`** / `7.95e-2` † | **`1.61e-4`** | **`1.06e-4`** | **32x faster** |
| `gwNRHME` (`NRHybSur3dq8-gwNRHME`) | 11 / 18 (non-spinning) | 376.8 ms | **`4.80e-5`** / `1.05e-1` † | **`8.18e-5`** | `1.60e-2` | **149x faster** |

† `SEOBNRv5EHM` (2 cases) and `gwNRHME` (1 case) hit local 2-D initial-condition optimizer misses
on short-window runs; their medians represent converged performance.

- **Pure emulation floor (`~1.2e-5` vs TEOB):** `55x` below the `TEOB-vs-NR` gap and `7x` below
  `SEOBNRv5EHM`'s NR gap, with zero-fit blind NR-label accuracy of `7.15e-4` on full-window NR runs.
- **Honest model comparison & LOO-CV check:** `SEOBNRv5EHM` is `~8x` closer to SXS NR than
  `TEOBResumS-Dalí` (`8.83e-5` vs `6.91e-4`), making a `peters_pn` surrogate of `SEOBNRv5EHM` an
  immediate next step. Empirical LOO-CV NR-residual calibration on 18 simulations overfits
  (`8.42e-4 -> 9.04e-4`, `improved: false`), so `eccsur v2` stays cleanly uncalibrated.

![Pillar 2 18-SXS 4-Model Benchmark](docs/figures/teob_v20_p2_sxs_competitors.png)

---

### Pillar 3 — Full Nonlinear 4-Detector H1–L1–V1–A1 Bilby PE, SXS NR Injections & P-P Calibration

Moving beyond single-detector linear Fisher approximations to full nonlinear **H1–L1–V1–A1
(LIGO-India A+)** Bilby + `dynesty` nested sampling (marginalized time & distance, exact TEOB
`nu = m_1 m_2 / (m_1 + m_2)^2` physical strain scaling, 4 modes):

1. **Nonlinear Circular-Template Spin-Bias & Evidence Ladder** (`SNR = 35`, 6 real 4-mode
   `TEOBResumS-Dalí` injections, `M = 60 Msun, q = 2, chi1 = 0.2, chi2 = -0.1, iota = 45°`):
   - Below detection (`e_ref <= 0.06`, `ln BF_{ecc/circ} <= +1.61`), circular `chi_eff` bias stays
     sub-`1σ` (`0.11–0.55σ`).
   - Right at strong Bayesian detection (`e_ref = 0.09`, `ln BF = +9.08`), circular bias jumps to
     **`+0.053` (`1.81σ`)** and **saturates** (`+0.036–0.039`, `1.3–1.7σ`) up to `e = 0.15`
     (`ln BF = +31.33`), confirming both the sign and nonlinear turnover of the inclined 4-mode
     Cutler–Vallisneri prediction.
   - 4-mode `eccsur v2` eliminates the spin bias (`|Delta chi_eff| <= 0.010` everywhere) and
     recovers `e_ref` within `0.5σ` for every eccentric injection (`< 0.3σ` for `e_ref >= 0.06`).
2. **Noisy Public SXS NR 4-Mode Injections** (`SNR = 30`, zero inverse crime):
   - `SXS:BBH:1355` (`q=1, e_ref=0.082`): **`ln BF = +2.28`**, **`e_rec = 0.081 ± 0.026`**,
     `M_tot = 77.2 ± 1.3` (truth `77.0`), `chi_eff = +0.005 ± 0.044` (truth `0.000`).
   - `SXS:BBH:1364` (`q=2, e_ref=0.070`): `ln BF = +0.17`, `e_rec = 0.038 ± 0.023` (truth inside
     90% CI), `chi_eff = -0.001 ± 0.041` (truth `0.000`).
   - `SXS:BBH:0089` (spinning `chi1 = -0.5, chi_eff = -0.250, e_ref = 0.034`): **`ln BF = +2.21`**,
     `M_tot = 60.5 ± 0.7` (truth `60.0`), **`chi_eff = -0.221 ± 0.035`**, `e_rec = 0.063 ± 0.023`.
3. **LVK-Standard Bilby P-P Calibration (`H1–L1–V1–A1`):**
   - `N = 32` noisy H1–L1–V1–A1 prior-draw injections (median `SNR = 28.9`) pass with **combined
     Fisher `p = 0.443`** and all 6 individual KS `p`-values in `[0.14, 0.76]` (`chirp_mass`: `0.14`,
     `mass_ratio`: `0.21`, `chi_eff`: `0.47`, **`eccentricity`: `0.76`**, **`d_L`: `0.42`**,
     `theta_jn`: `0.58`), confirming statistically unbiased posteriors and exact TEOB `nu` strain
     normalization.

![Pillar 3 Nonlinear Bilby PE, Spin Bias & P-P Calibration](docs/figures/teob_v20_p3_bilby_pe_pp.png)

---

### Pillar 4 — Real LIGO/Virgo GWOSC Open-Data Bayesian PE (`GW150914`, `GW170814`, `GW190521_074359`)

End-to-end 4-mode circular-vs-eccentric Bilby `dynesty` inference directly on public GWOSC strain
(4096 Hz, Welch median PSDs, 0.2 s Tukey-windowed whitened overlays, exact TEOB `nu` strain):

| Real Event (Network, Run) | Matched SNR | `M_tot,det` `[Msun]` (Circ / Ecc) | `chi_eff` (Circ / Ecc) | `d_L` `[Mpc]` (Circ / Ecc) | `ln BF_{ecc/circ}` | `90% UL` (`e_ref / e_20Hz / e_10Hz`) | GWTC-1/2 Ref `(M_det, chi_eff, d_L)` |
|---|---:|---|---|---|---|---|---|
| **`GW150914`** (H1+L1, O1) | `24.4` | `70.6±2.2` / `70.1±1.9` | `-0.05±0.07` / `-0.07±0.07` | `493±89` / `501±80` | **`-0.34 ± 0.70`** | `0.079 / 0.060 / 0.121` | `(70.6, -0.01, 440 +150/-170)` |
| **`GW170814`** (H1+L1+V1, O2) | `17.4` | `62.1±1.4` / `62.3±1.6` | `+0.06±0.06` / `+0.06±0.07` | `575±109` / `567±113` | **`-1.24 ± 0.71`** | `0.074 / 0.064 / 0.130` | `(62.6, +0.07, 580 +160/-210)` |
| **`GW190521_074359`** (H1+L1, O3a) | `25.0` | `91.4±2.5` / `92.1±2.6` | `+0.06±0.06` / `+0.05±0.07` | `1090±243` / `1127±276` | **`+0.68 ± 0.71`** | `0.143 / 0.084 / 0.167` | `(88.0, +0.09, 1240 +400/-570)` |

Effective spins and luminosity distances agree with the quoted GWTC-1/2 references within about `1σ`
for all three events, as do the detector-frame masses of `GW150914` and `GW170814`. For
`GW190521_074359` the mass lies `1.4–1.6` posterior `σ` above the quoted value (reference
uncertainty not included). There is
no statistically significant evidence for residual eccentricity (`|ln BF| <= 1.24`).

![Pillar 4 Real GWOSC Events](docs/figures/teob_v20_p4_gwosc_events.png)

---

### Foundations (v1.0.1): 8000 M 3G Measurability, Relative-Binning PE & Polyharmonic RBF vs FNO-1D

- **Residual eccentricity thresholds & 8000 M 3G gain** (single-detector Fisher, `SNR = 20`,
  merger-preserving window; [teob_v04_science](docs/results/teob_v04_science_2026-12-01.md),
  [teob_v10_complete](docs/results/teob_v10_complete_2026-12-01.md)):
  - `e_min(3σ, 20 Hz)` at `60 Msun` (`4000 M` multi-mode study, `q = 2`, `chi = 0.2, -0.1`): `0.133` (**aLIGO**), `0.097` (**LIGO A+ / LIGO-India**),
    `0.084` (**CE**), `0.093` (**ET-D**). In a separate non-spinning study, extending `4000 M -> 8000 M` (`0.58 ms`, **1,307x**
    speedup) improves CE and ET-D by **1.2x–1.4x**, reaching **`e_min(20 Hz) = 0.022`** at
    `SNR = 20` (`~0.004` at `SNR = 100`) in ET-D (`160 Msun`).
  - Adding `(2,1), (3,3), (4,4)` tightens `sigma(chi_eff)` by **3.3x** at `85°` inclination.
- **Standalone relative-binning MCMC (`22 s` CPU):** Recovers a held-out real `TEOBResumS-Dalí`
  signal (`e_ref = 0.0603`, `SNR = 25`, `77` bins) as `e_ref = 0.065 ± 0.028`, `chi_eff = -0.339 ±
  0.037` (extrinsic parameters fixed).
- **Meshfree Polyharmonic RBF vs Neural Operators (`FNO-1D`, `ResMLP`, `Random Fourier`):** On
  identical 5-D `TEOBResumS-Dalí` sets (`N_train = 1,382`, `N_test = 104`), `SVD + Quintic RBF`
  (`7.8e-5` white median, `22.9 s` fit, `0.29 ms` call) outperforms `Direct FNO-1D` (`2.9e-3`,
  `249 s`, `1.89 ms`) by **38x in accuracy**, **11x in training time**, and **6.4x in latency**,
  and `SVD + ResMLP` (`1.3e-1`) by `>1,600x`.

![Long-window 8000 M 3G study](docs/figures/teob_v10_long_window_3g.png)
![RBF vs Neural and FNO](docs/figures/teob_v10_neural_vs_rbf.png)

---

## Install

```bash
pip install ecc-surrogate                     # from PyPI (NumPy + SciPy only)
pip install "ecc-surrogate[plot,pe]"          # + matplotlib, Bilby
```

### Pretrained models

Checkpoints are 46–77 MB each, so they are attached to GitHub releases rather than shipped in
the wheel. Fetch them by name; each file is checked against its published SHA-256 before use and
cached (`$ECCSUR_CACHE`, default `~/.cache/eccsur` or `%LOCALAPPDATA%\eccsur`):

```bash
eccsur models                       # names, domains, accuracy, limitations
eccsur download-model seobnr-v3     # or: teob-v2, teob-e040-v3, precessing-v3, all
```

```python
from eccsur import load_model, make_bilby_waveform_generator
sur = load_model("seobnr-v3")                       # Surrogate (aligned spins, e <= 0.2)
wf = sur(q=2.0, chi1=0.2, chi2=-0.1, ecc=0.08, anomaly=1.0)
wfg = make_bilby_waveform_generator("seobnr-v3", duration=4.0, sampling_frequency=2048.0)
```

| Name | Status | Use it for |
|---|---|---|
| `seobnr-v3` | validated | aligned spins, `e ≤ 0.2`; closest to NR (`8.2e-5` median against 18 SXS runs) |
| `teob-v2` | validated | aligned spins, `e ≤ 0.2`, when TEOBResumS-Dalí is required |
| `teob-e040-v3` | validated | `0.2 < e ≤ 0.4`; worst case `~1e-2` above `e = 0.3` |
| `precessing-v3` | **experimental** | exploration only; single-spin precession, no Bilby support |

Full details and checksums: [docs/MODEL_CARDS.md](docs/MODEL_CARDS.md). The `--model` option
of the CLI accepts these names as well as file paths.

### From source

```bash
pip install -e ".[dev]"          # core NumPy/SciPy package + tests/plotting
pip install -e ".[pe]"           # optional: bilby[gw] for drop-in Bilby / dynesty PE
pip install -e ".[nr]"           # optional: sxs catalog for NR benchmarks
pip install -e ".[ml]"           # optional: PyTorch for NeuralSurrogate & FNOSurrogate
pip install -e ".[eob]"          # optional: pyseobnr for the SEOBNRv5EHM backend (v3.0)
pytest                           # TEOB / Bilby tests auto-skip unless EOBRun_module / bilby are installed
```

To generate new `TEOBResumS-Dalí` training sets (Linux / Colab / CI; **not needed** to evaluate
the pretrained `v2.0.0` `.npz` checkpoint on Windows, macOS, or Linux!):

```bash
sudo apt-get install -y libgsl-dev
git clone --depth 1 --branch v1.1.2-Dali https://github.com/teobresums/teobresums.git
cd teobresums/Python && pip install .
```

## Quick start (CLI, Python, & Bilby)

```bash
# 1. Build & adaptively refine a 5-D 4-mode surrogate with the v2.0 peters_pn manifold
BOX="--backend teob --bound q 1 3 --bound chi1 -0.5 0.5 --bound chi2 -0.5 0.5 \
     --bound ecc 0 0.3 --bound anomaly 0 6.283185307179586 --periodic anomaly \
     --t-start -4000 --t-end 50 --reference-time -4000 --ecc-max 0.2 --modes 22,21,33,44 --jobs 4"
eccsur generate $BOX --n 1800 --corners --out data/train.npz
eccsur generate $BOX --n 128 --method uniform --seed 7 --circular-fraction 0 --out data/test.npz
eccsur build    --train data/train.npz --feature-map peters_pn --tune-scales --out models/sur.npz
eccsur refine   --train data/train.npz --model models/sur.npz --n-add 450 --jobs 4 --out data/train_r1.npz
eccsur build    --train data/train_r1.npz --feature-map peters_pn --tune-scales --out models/sur_v2.npz
eccsur validate --model models/sur_v2.npz --test data/test.npz --total-mass 60 120 --json results/val.json

# 2. Residual eccentricity measurability, spin bias, and relative-binning PE
eccsur measurability --model models/sur_v2.npz --detectors aligo aplus ce et_d --masses 40 60 80 100 120 \
                     --snr 20 --json results/meas.json --plot results/meas.png
eccsur pe-demo       --model models/sur_v2.npz --detector aplus --total-mass 60 --snr 25 --ecc 0.06 \
                     --json results/pe.json --plot results/pe.png
```

```python
from eccsur import load_model, make_bilby_waveform_generator

# Works on ANY OS (Windows/macOS/Linux) with the pretrained v2.0.0 .npz checkpoint — no GSL/TEOB needed!
sur = load_model("teob-v2")                 # or Surrogate.load("path/to/checkpoint.npz")
wf = sur(q=2.0, chi1=0.2, chi2=-0.1, ecc=0.08, anomaly=1.0)
hp, hc = wf.polarizations(inclination=1.05, phi_ref=0.0)   # (2,2)+(2,1)+(3,3)+(4,4)

# Drop-in Bilby (pass path string for zero-copy npool>1 multiprocessing + exact TEOB nu strain scaling):
wfg = make_bilby_waveform_generator(
    "teob-v2",                               # a registered name or a checkpoint path
    duration=4.0, sampling_frequency=2048.0, minimum_frequency=20.0,
)
# -> bilby.gw.likelihood.GravitationalWaveTransient(ifos, wfg, time_marginalization=True, distance_marginalization=True)
# -> or RelativeBinningGravitationalWaveTransient(ifos, wfg_rb, fiducial_parameters=...)
```

## Layout

| Module | Purpose |
|---|---|
| `eccsur.modes` | TEOBResumS `KINDEX` mode map, Wigner-$d$ `${}_{-2}Y_{\ell m}`, co-orbital transforms, polarisation synthesis |
| `eccsur.generators` | TEOBResumS-Dalí and SEOBNRv5EHM multi-mode generators (shared conventions via `standardize_modes`), Newtonian toy backend |
| `eccsur.precession` | Wigner-D rotations, minimal-rotation co-precessing frame, canonical source frame, precessing data sets, `PrecessingSurrogate` |
| `eccsur.eccentricity` | standardised `e_gw`, `l_gw`, reference-frequency mapping (`measure_at_frequency`), Peters scaling |
| `eccsur.sampling` | parameter boxes, Sobol/Halton/LHS designs, polar `(e, l)`, `(chi_eff, chi_a)`, GR `peters_pn` manifold |
| `eccsur.dataset` | aligned multi-mode waveform sets, reference relabelling, dataset concatenation |
| `eccsur.reduced_basis`, `eccsur.surrogate` | SVD bases, DEIM/EIM empirical time nodes, parity-split co-orbital RBF, Rippa LOO tuning |
| `eccsur.adaptive` | LOO-guided kriging-believer batch enrichment with node-crowding protection |
| `eccsur.metrics`, `eccsur.validate` | white & PSD mismatches (`aligo`, `aplus`, `ce`, `et_d`), real-strain polarization mismatch |
| `eccsur.measurability` | fixed-grid Cartesian `(e_x, e_y)` Fisher matrix, distinguishability, Cutler–Vallisneri spin bias |
| `eccsur.likelihood` | exact & sparse-DFT relative-binning likelihoods, affine-invariant ensemble MCMC |
| `eccsur.bilby_plugin` | drop-in Bilby aligned & 7-D precessing TD/FD source models, `reference_frequency` (Hz), `fallback_model`, exact `nu` scaling |
| `eccsur.pycbc_plugin` | registered PyCBC `td`/`fd` entry points (`eccsur_seobnr`, `eccsur_teob`, `eccsur_teob_e040`) and pure-NumPy strain arrays |
| `eccsur.hybrid` | 1.5PN + Peters (1964) $C^1$ early-inspiral stitcher (down to `20 Hz` for light BBHs) and `f_ref` (Hz) -> `t_ref` mapper |
| `eccsur.jax_backend` | stateless vectorized NumPy & optional `jax.jit`/`vmap` evaluator with exact analytical parameter Jacobians |
| `eccsur.uq` | Rippa-LOO conformal uncertainty estimator and `HybridSurrogateEvaluator` automatic OOD router |
| `eccsur.neural` | `RandomFourierSurrogate`, PyTorch `NeuralSurrogate` (ResMLP), and `FNOSurrogate` (1-D FNO) |
| `examples/` | ready-to-run `bilby_pipe` / Asimov `.ini`, PyCBC matched filter, and JAX/UQ batch scripts |
| `paper/` | APS/PRD methods LaTeX manuscript (`paper/main.tex`) and JOSS submission (`paper/joss/paper.md`) |
| `benchmarks/` | `train_wide_v4.py` (`q<=6, chi<=0.8, e<=0.4`), `train_precessing_9d.py` (2-spin), `submit_slurm_v4.sh`, v3/Pillar 1–4 drivers |
| `docs/index.html` | standalone offline interactive scientific report and residual-eccentricity calculator |
| `notebooks/colab_teob_dali.ipynb` | end-to-end Google Colab notebook |

## Roadmap

- [x] TEOBResumS-Dalí built and tested in CI; reference-time `(e, l)` labels cross-checked against `gw_eccentricity` (`4.8e-5` rel)
- [x] Non-spinning 3-D surrogate (`4.1e-6` median at `4000 M`; `6.6e-7` median, `1,307x` speedup at `8000 M`)
- [x] Multi-mode aligned-spin eccentric surrogate (`(2,2), (2,1), (3,3), (4,4)`) in co-orbital frame (`< 1e-12` vs `TEOBResumS`)
- [x] **Pillar 1 (`v2.0`):** GR $m$-parity Peters-flux + 1.5PN manifold breaking `< 1e-3` worst-case everywhere (`3.48e-4` white, `5.11e-4` aLIGO 60 Msun)
- [x] **Pillar 2 (`v2.0`):** 18-simulation public SXS NR 4-model benchmark (`eccsur v2` vs `TEOBResumS-Dalí`, `SEOBNRv5EHM`, `gwNRHME`) + blind NR-label test + honest LOO-CV NR-residual study
- [x] **Pillar 3 (`v2.0`):** Full nonlinear 4-detector H1–L1–V1–A1 Bilby PE spin-bias ladder, 3 noisy SXS NR injections, and LVK-standard P-P posterior calibration
- [x] **Pillar 4 (`v2.0`):** Real LIGO/Virgo GWOSC open-data Bayesian PE on `GW150914`, `GW170814`, and `GW190521_074359` (with exact TEOB `nu` scaling matching GWTC-1/2)
- [x] Controlled comparison with learned surrogates (`Direct FNO-1D`, `Random Fourier`, `ResMLP`)
- [x] **v3.0:** `peters_pn` surrogate trained on `SEOBNRv5EHM` (`8.2e-5` median against 18 SXS NR runs, `3.4 ms`)
- [x] **v3.0:** TEOB surrogate to `e ≤ 0.4` (worst case `~1e-2` above `e = 0.3`)
- [x] **v3.0:** 7-D single-spin precessing eccentric prototype (`7.3e-4` median, worst orientation)
- [x] **v3.2:** `reference_frequency` (Hz) mapping, 1.5PN/Peters early-inspiral hybrid (`M ~ 20–40 Msun` @ `20 Hz`), registered `PyCBC` entry points, 7-D precessing Bilby source models, `DifferentiableSurrogate` (analytical Jacobians + optional `jax.jit`), conformal UQ router, LVK `bilby_pipe`/Asimov examples, and `CITATION.cff`
- [ ] Precessing: adaptive enrichment of the odd co-precessing modes at `e > 0.15`, two-spin (9-D) precession (Bilby adapter done, accuracy still experimental)
- [ ] `e > 0.3`: denser sampling to bring the worst case below `1e-3`; SEOBNRv5EHM beyond `e = 0.2`
- [x] **v3.1:** pretrained checkpoints by name with SHA-256 verification, model cards, clean-install CI on Linux/Windows/macOS (Python 3.10–3.12), corrupt-checkpoint handling
- [x] **Archival citation:** Zenodo DOI [`10.5281/zenodo.25247159`](https://doi.org/10.5281/zenodo.25247159) (`v3.2.1`: `10.5281/zenodo.25247160`), `CITATION.cff`, `.zenodo.json`, and automated TeXLive PDF compilation (`.github/workflows/paper.yml`)
- [ ] Wider validation: more SXS NR simulations (including `e > 0.2`), independent Bilby injection campaigns with the v3 models, independent reproduction by other groups
- [ ] Reproducibility across BLAS builds and memory/batch benchmarks in CI

## References (checked on arXiv)

- Peters quadrupole radiation flux: Peters, Phys. Rev. 136, B1224 (1964).
- TEOBResumS eccentric model: Chiaramello & Nagar, arXiv:2001.11736; Nagar, Bonino & Rettegno, arXiv:2101.08624. Code: https://github.com/teobresums/teobresums (GPL-3.0; not bundled here).
- Competitor eccentric models: Gamboa et al., *SEOBNRv5EHM*, arXiv:2412.12823; Islam et al., *gwharmone*, arXiv:2504.12420; Nee et al., *NRSurE_q4NoSpin_22*, arXiv:2510.00106; Islam et al., *gwNRHME*, arXiv:2604.17868.
- Eccentricity definition: Shaikh et al., arXiv:2302.11257; `gw_eccentricity` package.
- DEIM / EIM & reduced-order surrogates: Chaturantabut & Sorensen, SIAM J. Sci. Comput. 32 (2010); Field et al., PRX 4, 031006 (2014).
- Bilby, relative binning & meshfree PE: Ashton et al., ApJS 241, 27 (2019); Zackay, Dai & Venumadhav, arXiv:1806.08792; Sharma, Pathak, Roy & Sengupta, arXiv:2508.04172.
- Measuring residual eccentricity, spin bias & GWTC events: Cutler & Vallisneri, PRD 76, 104018 (2007); Lower et al., arXiv:1806.05350; Romero-Shaw et al., arXiv:2206.14695; Saini, arXiv:2308.07565; Fumagalli et al., arXiv:2405.14945; Iglesias et al., arXiv:2208.01766; Gupte et al., arXiv:2404.14286.
- Public NR & GW open data: Boyle et al., *SXS BBH Catalog*, CQG 36, 195006 (2019); Abbott et al., *GWTC-1/GWTC-2 / GWOSC*, PRX 9, 031040 (2019) & PRX 11, 021053 (2021).

## License

MIT for this code. TEOBResumS is a separate GPL-3.0 project that you install yourself. This
repository does not include or modify its source.
