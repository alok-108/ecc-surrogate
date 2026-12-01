# ecc-surrogate

Fast multi-mode, aligned-spin surrogate models and residual-eccentricity parameter-estimation
tools for the eccentric effective-one-body waveform model **TEOBResumS-Dalí**. Evaluates
eccentric binary-black-hole waveforms in **`0.19–2.0 ms`** on CPU — **`135x` to `4,426x`**
faster than `TEOBResumS-Dalí` — with drop-in **Bilby** and **Relative Binning** support to
answer **how well residual eccentricity can be measured**.

> **Release `v1.0.0` (Dec 2026):** Every physics number below is verified on GitHub Actions CI
> against real **TEOBResumS-Dalí (`v1.1.2-Dali`)**, real public **SXS Numerical Relativity**
> eccentric catalog waveforms, and **PyTorch CPU** neural / Fourier Neural Operator baselines.
> Interactive offline report: [docs/index.html](docs/index.html).

---

## Verified Highlights (real TEOBResumS-Dalí `v1.1.2-Dali` & public SXS NR)

### 1. Surrogate accuracy, duration, and speed

Labels are standardised `(e_ref, l_ref)` measured at the window start (`t_ref = -4000 M` or
`-8000 M`) with free mean anomaly; held-out test waveforms are drawn uniformly.

| Model | Window | Modes | Training waveforms | White `(2,2)` med / max | aLIGO `60 Msun` med / max | aLIGO `120 Msun` med / max | Single call | Speedup |
|---|---|---|---:|---|---|---|---|---:|
| Non-spinning `q 1–3, e <= 0.2` (3-D) | `-4000 M` | `(2,2)` | 441 | `4.1e-6 / 5.8e-4` | `1.5e-6 / 2.1e-4` | `3.9e-7 / 4.8e-5` | 0.2–0.6 ms | ~500–1000x |
| **Long-window 3-D `q 1–3, e <= 0.2`** | **`-8000 M`** | **`(2,2)`** | **542** | **`6.6e-7 / 3.0e-4`** | **`4.3e-7 / 3.1e-4`** | **`1.6e-7 / 7.7e-5`** | **0.19 ms** | **4,426x** |
| Aligned-spin `q 1–3, \|chi\| <= 0.5` (5-D) | `-4000 M` | `(2,2)` | 3524 | `1.2e-5 / 2.6e-3` | `8.6e-6 / 5.6e-3` | `2.2e-6 / 1.7e-3` | 0.2–0.6 ms | ~500–1000x |
| **Aligned-spin multi-mode (5-D, LOO-adaptive)** | **`-4000 M`** | **`(2,2),(2,1),(3,3),(4,4)`** | **2137** | **`3.6e-5 / 4.9e-3`** | **`3.5e-5 / 3.6e-3`** | **`9.1e-6 / 8.8e-4`** | **1.7–2.0 ms** | **135–153x** |

Higher modes are decomposed in the co-orbital frame `h^{co}_{lm} = h_{lm} exp(+i (m/2) phi_22)`
(smooth through zero for odd-`m` modes at equal mass/spin) and stacked into one shared-kernel
RBF evaluation; polarization synthesis matches `TEOBResumS`'s `compute_hpc` to `< 1e-12`.

![convergence](docs/figures/convergence_teob.png)

### 2. LOO-guided adaptive enrichment (5-D multi-mode, equal budget)

Two rounds of exact Rippa leave-one-out adaptive refinement (`eccsur refine`, `1552 -> 2137`
waveforms) cut worst-case errors across every mode and polarization by **1.7x to 7.4x** vs
uniform Sobol (`2038` waveforms) on 104 held-out `TEOBResumS-Dalí` waveforms:

| Metric (`104` held-out waveforms) | Uniform Sobol (`N=2038`) med / max | LOO-Adaptive (`N=2137`) med / max | Worst-case gain |
|---|---|---|---|
| `(2,2)` aLIGO 60 Msun / 120 Msun | `2.8e-5 / 8.6e-3` · `7.2e-6 / 3.1e-3` | `3.5e-5 / 3.6e-3` · `9.1e-6 / 8.8e-4` | **2.3x / 3.6x** |
| `(2,1)` / `(3,3)` / `(4,4)` white max | `3.9e-1` / `4.3e-2` / `7.8e-2` | `5.3e-2` / `2.0e-2` / `3.6e-2` | **7.4x / 2.1x / 2.1x** |
| 4-mode pol `60°` / `90°` (`60 Msun`) | `1.0e-4 / 1.6e-2` · `1.2e-4 / 1.9e-2` | `1.0e-4 / 4.8e-3` · `1.4e-4 / 6.5e-3` | **3.3x / 2.9x** |

![Multi-mode adaptive comparison](docs/figures/teob_v04_multimode_adaptive.png)

### 3. Residual eccentricity measurability, 8000 M 3G gain, and Cutler–Vallisneri spin bias

Full tables: [teob_v04_science_2026-12-01.md](docs/results/teob_v04_science_2026-12-01.md) and
[teob_v10_complete_2026-12-01.md](docs/results/teob_v10_complete_2026-12-01.md).

- **Detector thresholds (`SNR = 20`, exact `1/SNR` scaling):**
  - *5-D aligned-spin (`-4000 M`, `q = 2, chi1 = 0.2, chi2 = -0.1`):* at `M = 60 Msun`,
    `e_min(3σ, 20 Hz) = 0.126` (**aLIGO**), `0.103` (**LIGO A+ / LIGO-India**), `0.100` (**ET-D**);
    at `M = 120 Msun`, `0.109 -> 0.065 (A+) -> 0.045 (ET-D)`.
  - *Long-window `-8000 M` vs `-4000 M` (`q = 2`, non-spinning, reaching `f_start = 5.4 Hz` at `160 Msun`):*
    doubling inspiral duration cuts `e_min(3σ, 20 Hz)` by **1.35x–2.41x** across all 4 detectors,
    reaching **`0.029` (LIGO A+)**, **`0.021` (Cosmic Explorer)**, and **`0.019` (ET-D)** at `SNR = 20`
    (`e_min(20 Hz) ~ 0.0037` at `SNR = 100` in ET-D!).
- **Higher-mode degeneracy breaking (`q = 2.5, M = 80 Msun, LIGO A+, SNR = 20`):**
  Adding `(2,1), (3,3), (4,4)` cuts `sigma(chi_eff)` by **3.45x** (`0.208 -> 0.060`) and tightens
  `sigma_e` by **6.2%** at edge-on inclination.
- **Cutler–Vallisneri circular-template spin bias (`M = 60 Msun, LIGO A+`):**
  Fitting eccentric signals with quasi-circular templates biases `chi_eff` **negatively**
  (`-0.114` at `e_ref = 0.02`, `-0.282` at `e_ref = 0.05`), crossing `1 sigma` statistical
  error at **`e_ref ~ 0.042` (`SNR = 20`)** and **`e_ref ~ 0.017` (`SNR = 50`)** — well before
  eccentricity is `3 sigma` detectable.

![Measurability and spin bias](docs/figures/teob_v04_measurability.png)
![Long-window 8000 M 3G study](docs/figures/teob_v10_long_window_3g.png)

### 4. Zero-inverse-crime relative-binning Bayesian PE recovery

Injecting a **real held-out TEOBResumS-Dalí waveform** (`M = 60 Msun, q = 1.852, chi_eff = -0.336,
e_ref = 0.0603`, `LIGO A+`, `SNR = 25`) and recovering all 6 parameters using the surrogate inside
`RelativeBinningLikelihood` (`77` frequency bins, `|logL_RB - logL_exact| = 0.24 / 308.4 = 0.08%`)
takes **`16.9 s`** on CPU:

- Recovered **`e_ref = 0.0588 ± 0.0264`** (truth `0.0603`, Fisher `1σ = 0.0317`),
  **`M_tot = 60.26 ± 0.86`**, **`q = 1.860 ± 0.100`**, **`chi_eff = -0.312 ± 0.045`**.
- Real `TEOBResumS-Dalí` circular null injection (`e_true = 0.0`) recovers
  `(e_x, e_y) = (-0.003 ± 0.027, -0.003 ± 0.028)` with 95% upper limit `e_ref < 0.070`.

![Relative-binning Bayesian recovery](docs/figures/teob_v04_pe_recovery.png)

### 5. Public SXS Numerical Relativity three-way systematics (`6` simulations)

Across 6 public eccentric SXS NR simulations (`SXS:BBH:1355, 1356, 1364, 1365, 1371`, and
aligned-spin `SXS:BBH:0089` with `chi1 = -0.5`), blind evaluation of our 5-D surrogate shows
that **surrogate emulation error is 20x–375x smaller than EOB-vs-NR systematics**:

- Median white mismatch: **`Surrogate vs TEOB = 3.0e-5`** vs **`TEOB vs SXS NR = 5.7e-4`**
  (`Surrogate vs SXS NR = 6.4e-4`; aLIGO 60 Msun down to `1.3e-6` vs `5.0e-4` on `SXS:BBH:1364`).

![SXS NR systematics](docs/figures/teob_v10_sxs_nr_systematics.png)

### 6. Polyharmonic RBF vs Learned Neural & Fourier Neural Operator (`FNO-1D`)

Controlled head-to-head benchmark on identical 5-D aligned-spin `TEOBResumS-Dalí` sets
(`N_train = 1382`, `N_test = 104`, same `(chi_eff, chi_a, e cos l, e sin l)` coordinates):

| Surrogate | Fit time | White med / max | aLIGO `60 Msun` med / max | Single call | Batched / wf |
|---|---:|---|---|---:|---:|
| **SVD + Quintic RBF (`eccsur`)** | **22.9 s** | **7.8e-5 / 1.1e-2** | **8.6e-5 / 7.9e-3** | **0.29 ms** | 0.097 ms |
| Direct FNO-1D (PyTorch, 673k params) | 249.0 s | 2.9e-3 / 1.3e-2 | 3.2e-3 / 2.2e-2 | 1.89 ms | 0.312 ms |
| SVD + Random Fourier (147k params) | 3.9 s | 3.1e-3 / 8.5e-2 | 4.0e-3 / 9.7e-2 | 0.30 ms | **0.065 ms** |
| SVD + ResMLP (PyTorch, 602k params) | 66.5 s | 1.3e-1 / 6.3e-1 | 2.8e-2 / 2.1e-1 | 0.67 ms | 0.079 ms |

Meshfree polyharmonic RBF beats the best neural operator (`FNO-1D`) by **38x in accuracy**,
**11x in training time**, and **6.4x in single-call latency** in the `N ~ 10^3–10^4` smooth
5-D regime, while `FNO-1D` outperforms coefficient-wise `ResMLP` by **43x** by preserving
global temporal phase coherence.

![RBF vs Neural and FNO](docs/figures/teob_v10_neural_vs_rbf.png)

---

## Install

```bash
pip install -e ".[dev]"          # core NumPy/SciPy package + tests/plotting
pip install -e ".[ml]"           # optional: PyTorch for NeuralSurrogate & FNOSurrogate
pip install -e ".[pe]"           # optional: Bilby for make_bilby_waveform_generator
pip install -e ".[nr]"           # optional: sxs catalog for NR systematics
pytest                           # 61 tests (4 TEOB tests skipped unless EOBRun_module is installed)
```

To generate new `TEOBResumS-Dalí` training sets (Linux / Colab / CI; not needed to evaluate
pretrained `.npz` surrogate checkpoints on any OS!):

```bash
sudo apt-get install -y libgsl-dev
git clone --depth 1 --branch v1.1.2-Dali https://github.com/teobresums/teobresums.git
cd teobresums/Python && pip install .
```

## Quick start (CLI, Python, & Bilby)

```bash
# 1. Generate multi-mode aligned-spin sets, fit, adaptively refine, and validate
BOX="--backend teob --bound q 1 3 --bound chi1 -0.5 0.5 --bound chi2 -0.5 0.5 \
     --bound ecc 0 0.3 --bound anomaly 0 6.283185307179586 --periodic anomaly \
     --t-start -4000 --t-end 50 --reference-time -4000 --ecc-max 0.2 --modes 22,21,33,44 --jobs 4"
eccsur generate $BOX --n 1800 --corners --out data/train.npz
eccsur generate $BOX --n 128 --method uniform --seed 7 --circular-fraction 0 --out data/test.npz
eccsur build    --train data/train.npz --spin-basis eff --tune-scales --out models/sur.npz
eccsur refine   --train data/train.npz --model models/sur.npz --n-add 300 --jobs 4 --out data/train_ref.npz
eccsur build    --train data/train_ref.npz --spin-basis eff --tune-scales --out models/sur_ref.npz
eccsur validate --model models/sur_ref.npz --test data/test.npz --total-mass 60 120 --json results/val.json

# 2. Residual eccentricity measurability, spin bias, and relative-binning PE
eccsur measurability --model models/sur_ref.npz --detectors aligo aplus ce et_d --masses 40 60 80 100 120 \
                     --snr 20 --json results/meas.json --plot results/meas.png
eccsur pe-demo       --model models/sur_ref.npz --detector aplus --total-mass 60 --snr 25 --ecc 0.06 \
                     --json results/pe.json --plot results/pe.png
```

```python
from eccsur import Surrogate, fisher_analysis, eccsur_frequency_domain_source_model

# Works on ANY OS (Windows/macOS/Linux) with a pretrained .npz checkpoint — no GSL/TEOB needed!
sur = Surrogate.load("surrogate_v1_teob_dali_5d_4mode.npz")
wf = sur(q=2.0, chi1=0.2, chi2=-0.1, ecc=0.08, anomaly=1.0)
hp, hc = wf.polarizations(inclination=1.05, phi_ref=0.0)   # (2,2)+(2,1)+(3,3)+(4,4)

# Drop-in Bilby frequency-domain source model:
#   wfg = make_bilby_waveform_generator(sur, duration=4.0, sampling_frequency=2048.0)
```

## Layout

| Module | Purpose |
|---|---|
| `eccsur.modes` | TEOBResumS `KINDEX` mode map, Wigner-$d$ `${}_{-2}Y_{\ell m}`, co-orbital transforms, polarisation synthesis |
| `eccsur.generators` | TEOBResumS-Dalí multi-mode generator and Newtonian toy backend; cubic-spline peak alignment |
| `eccsur.eccentricity` | standardised `e_gw`, `l_gw`, reference-frequency mapping (`measure_at_frequency`), Peters scaling |
| `eccsur.sampling` | parameter boxes, Sobol/Halton/LHS designs, periodic & polar `(e, l)`, `(chi_eff, chi_a)` |
| `eccsur.dataset` | aligned multi-mode waveform sets, reference relabelling, dataset concatenation |
| `eccsur.reduced_basis`, `eccsur.surrogate` | SVD bases, DEIM/EIM empirical time nodes, co-orbital multi-mode RBF, Rippa LOO tuning |
| `eccsur.adaptive` | LOO-guided kriging-believer batch enrichment with node-crowding protection |
| `eccsur.metrics`, `eccsur.validate` | white & PSD mismatches (`aligo`, `aplus`, `ce`, `et_d`), real-strain polarization mismatch |
| `eccsur.measurability` | fixed-grid Cartesian `(e_x, e_y)` Fisher matrix, distinguishability, Cutler–Vallisneri spin bias |
| `eccsur.likelihood` | exact & sparse-DFT relative-binning likelihoods, affine-invariant ensemble MCMC |
| `eccsur.bilby_plugin` | drop-in Bilby TD/FD source models & `WaveformGenerator` builder with physical SI scaling |
| `eccsur.neural` | `RandomFourierSurrogate`, PyTorch `NeuralSurrogate` (ResMLP), and `FNOSurrogate` (1-D FNO) |
| `benchmarks/` | convergence, `gw_eccentricity` cross-check, v0.4 science, 8000 M 3G, SXS NR, and Neural vs RBF |
| `docs/index.html` | standalone offline interactive scientific report and residual-eccentricity calculator |
| `notebooks/colab_teob_dali.ipynb` | end-to-end Google Colab notebook |

## Completed Roadmap

- [x] TEOBResumS-Dalí built and tested in CI; surrogate pipeline with mismatches and benchmarks
- [x] Reference-time `(e, l)` labels with the standardised definition, cross-checked against `gw_eccentricity` (`4.8e-5` rel)
- [x] Non-spinning 3-D surrogate (`4.1e-6` median at `4000 M`; `6.6e-7` median, `4,426x` speedup at `8000 M`)
- [x] Aligned spins (5-D): `(chi_eff, chi_a)` + Rippa LOO length scales (`1.2e-5` median at `N = 3524`)
- [x] Multi-mode aligned-spin eccentric surrogate (`(2,2), (2,1), (3,3), (4,4)`) in co-orbital frame (`< 1e-12` vs `TEOBResumS`)
- [x] LOO-guided adaptive enrichment (`eccsur refine`) cutting worst-case 5-D multi-mode errors 2–7x
- [x] Reference-frequency eccentricity mapping (`10 / 20 Hz`) + Peters evolution + DEIM/EIM empirical time nodes
- [x] Residual eccentricity measurability (`aLIGO`, `A+`, `CE`, `ET-D`), Cutler–Vallisneri spin bias, & zero-inverse-crime relative-binning PE
- [x] Drop-in Bilby TD/FD waveform source-model plugin (`eccsur.bilby_plugin`)
- [x] Long-window (`-8000 M`) 3G low-frequency coverage (`f_start = 5.4 Hz` at `160 Msun`, `e_min = 0.019` at `SNR=20` in ET-D)
- [x] Public SXS Numerical Relativity three-way systematics (`6` simulations; surrogate error 20–375x below EOB-vs-NR systematics)
- [x] Controlled comparison with learned surrogates (Random Fourier, PyTorch ResMLP, Direct FNO-1D)

## References (checked on arXiv)

- TEOBResumS eccentric model: Chiaramello & Nagar, arXiv:2001.11736; Nagar, Bonino & Rettegno, arXiv:2101.08624. Code: https://github.com/teobresums/teobresums (GPL-3.0; not bundled here).
- Eccentricity definition: Shaikh et al., arXiv:2302.11257; `gw_eccentricity` package.
- Eccentric surrogates: Islam et al., *gwharmone*, arXiv:2504.12420; Nee et al., *NRSurE_q4NoSpin_22*, arXiv:2510.00106; Islam et al., *gwNRHME*, arXiv:2604.17868.
- DEIM / EIM & reduced-order surrogates: Chaturantabut & Sorensen, SIAM J. Sci. Comput. 32 (2010); Field et al., PRX 4, 031006 (2014).
- Relative binning & meshfree PE: Zackay, Dai & Venumadhav, arXiv:1806.08792; Sharma, Pathak, Roy & Sengupta, arXiv:2508.04172.
- Measuring residual eccentricity & spin bias: Cutler & Vallisneri, PRD 76, 104018 (2007); Lower et al., arXiv:1806.05350; Saini, arXiv:2308.07565; Fumagalli et al., arXiv:2405.14945.
- Public NR catalog: Boyle et al., *The SXS Collaboration catalog of binary black hole simulations*, CQG 36, 195006 (2019).

## License

MIT for this code. TEOBResumS is a separate GPL-3.0 project that you install yourself. This
repository does not include or modify its source.
